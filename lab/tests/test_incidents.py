"""Incident API tests use only generated pixel patterns in isolated temporary storage."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import foul
from service.api import incidents
from service.api.app import create_app
from service.api.store import Settings, read_json, write_json
from test_api import wait


class StubModel:
    provenance = {"model": "stub"}
    heads = [lambda batch, mask: torch.tensor([-0.25])] * 4

    def feature(self, rgb):
        return torch.ones(512, dtype=torch.float16)


class IncidentAPI(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.settings = Settings(Path(d.name), 2, "127.0.0.1", 8765)
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.app.state.jobs.queue.join)
        self.ready = patch.object(foul, "availability", return_value={"available": True})
        self.stub = patch.object(incidents, "model_for", return_value=StubModel())
        self.ready.start()
        self.stub.start()
        self.addCleanup(self.ready.stop)
        self.addCleanup(self.stub.stop)
        self.views = [self.upload(i) for i in (1, 2)]

    def upload(self, seed):
        path = self.settings.data_dir / "test.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        for i in range(30):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            cv2.circle(frame, (i + 8, seed * 8), 5, (255, 180, 10), -1)
            writer.write(frame)
        writer.release()
        res = self.client.post("/api/videos", files={"file": ("pattern.avi", path.read_bytes())}, data={"authorised": "true"})
        self.assertEqual(res.status_code, 201)
        return dict(video_id=res.json()["id"], start=4, end=27)

    def submit(self, views, status=202, **params):
        r = self.client.post("/api/incidents", json=dict(views=views, title="Review", **{"same_incident": True, **params}))
        self.assertEqual(r.status_code, status, r.text)
        return r.json()

    def test_reject_bad_groups_ranges_untrusted_sources_and_threshold_overrides(self):
        a, b = self.views
        for invalid in ([], [a] * 5, [a, a], [a, self.upload(1)], [dict(a, end=30)], [dict(a, start=-1)],
                        [dict(a, start=False)], [dict(a, end=5)], [dict(a, end=999)], [dict(a, video_id="../source")]):
            self.submit(invalid, 422)
        self.submit([a], 422, threshold=.1)
        self.submit(self.views, 422, same_incident=False)
        self.submit([a, dict(b, video_id="000000000000")], 404)
        path = self.app.state.store.video_dir(b["video_id"]) / "meta.json"
        write_json(path, dict(read_json(path), authorisation_acknowledged=False))
        self.submit(self.views, 403)
        with patch.object(foul, "availability", return_value={"available": False, "issues": ["Missing weights"]}):
            self.submit([a], 503)
        self.assertEqual(self.client.get("/api/jobs").json(), [])

    def test_four_view_result_persists_with_samples_and_is_removed_with_any_source(self):
        views = self.views + [self.upload(3), self.upload(4)]
        jid = self.submit(views)["id"]
        job = wait(self.client, jid)
        self.assertEqual(job["status"], "succeeded", job)
        self.assertEqual(job["stages"], dict.fromkeys(incidents.STAGES, "done"))
        url = f"/api/incidents/{jid}"
        result = self.client.get(url).json()
        self.assertEqual(result["label"], "no_foul")
        self.assertEqual(result["foul_votes"], 0)
        self.assertEqual(len(result["views"]), 4)
        self.assertEqual(result["views"][3]["samples"], foul.sample_indices(4, 27))
        self.assertEqual(self.client.get(url + "/samples/3").headers["content-type"], "image/jpeg")
        self.assertEqual(self.client.get(url + "/samples/4").status_code, 404)
        self.assertIn("attachment", self.client.get(url + "?download=true").headers["content-disposition"])
        self.assertEqual(self.client.get(f"/api/jobs/{jid}/report").status_code, 400)
        with TestClient(create_app(self.settings)) as restarted:
            self.assertEqual(restarted.get(url).json(), result)
            removed = restarted.delete("/api/videos/" + views[2]["video_id"]).json()
            self.assertEqual(removed["analyses_deleted"], [jid])
            self.assertEqual(restarted.get(url).status_code, 404)
            self.assertEqual(len(restarted.get("/api/videos").json()), 3)

    def test_changed_secondary_upload_fails_closed(self):
        self.app.state.store.video_path(self.views[1]["video_id"]).write_bytes(b"changed")
        jid = self.submit(self.views)["id"]
        job = wait(self.client, jid)
        self.assertEqual(job["status"], "failed")
        self.assertIn("View 2", job["error"])
        self.assertEqual(self.client.get(f"/api/incidents/{jid}").status_code, 409)
        self.assertEqual(self.client.get(f"/api/incidents/{jid}/samples/0").status_code, 409)

    def test_cancel_keeps_secondary_source_locked_until_stopped_then_retries_all_views(self):
        started, resume = threading.Event(), threading.Event()

        def pause(rgb):
            started.set()
            resume.wait(10)
            return torch.ones(512)

        with patch.object(StubModel, "feature", side_effect=pause):
            jid = self.submit(self.views)["id"]
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(self.client.delete("/api/videos/" + self.views[1]["video_id"]).status_code, 409)
                self.client.post(f"/api/jobs/{jid}/cancel")
            finally:
                resume.set()
            self.assertEqual(wait(self.client, jid)["status"], "cancelled")
        self.assertEqual(self.client.get(f"/api/incidents/{jid}").status_code, 409)
        retry = self.client.post(f"/api/jobs/{jid}/retry").json()
        self.assertEqual(retry["config"]["views"], self.views)
        self.assertEqual(wait(self.client, retry["id"])["status"], "succeeded")

    def test_scripted_demo_runs_as_a_check_without_a_decision(self):
        demo = self.client.post("/api/demo/synthetic", json={"frames": 60}).json()
        view = dict(video_id=demo["id"], start=0, end=59)
        self.submit([view, self.views[0]], 422)
        jid = self.submit([view])["id"]
        self.assertEqual(wait(self.client, jid)["status"], "succeeded")
        result = self.client.get(f"/api/incidents/{jid}").json()
        self.assertTrue(result["synthetic"])
        self.assertIsNone(result["label"])
        self.assertIsNone(result["foul_votes"])

    @unittest.skipUnless(os.environ.get("FOULPRAISAL_ORIGINAL_AI") and foul.locations()[1].is_file(),
                         "Requires local V7c and R(2+1)D-18")
    def test_frozen_models_from_upload_to_download_on_generated_patterns(self):
        self.stub.stop()
        self.ready.stop()
        self.assertTrue(self.client.get("/api/models").json()["foul"]["available"])
        jid = self.submit(self.views)["id"]
        job = wait(self.client, jid)
        self.assertEqual(job["status"], "succeeded", job)
        data = self.client.get(f"/api/incidents/{jid}").json()
        self.assertEqual(len(data["provenance"]["checkpoints"]), 4)
        self.assertEqual(data["provenance"]["backbone_sha256"], foul.BACKBONE_SHA256)
        scores = [head["score"] for head in data["heads"]]
        self.assertEqual(len(scores), 4)
        self.assertEqual(data["foul_score"], sum(scores) / 4)
        self.assertEqual(data["label"], "foul" if data["foul_score"] >= .5 else "no_foul")


if __name__ == "__main__":
    unittest.main()
