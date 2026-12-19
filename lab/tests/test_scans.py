"""Exercise the complete scan lifecycle with generated pixels and deterministic logits."""
import csv
import hashlib
import io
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


class PixelStub:
    """A bright band in fake footage supplies a known peak for timing assertions."""
    provenance = {"model": "test-only"}
    heads = [lambda batch, mask: batch[:, 0, :1]] * 4

    def feature(self, rgb):
        return torch.full((512,), (float(rgb.mean()) - 120) / 40)


class ScanAPI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.settings = Settings(Path(temp.name), 1, "127.0.0.1", 8765, max_match_mb=2)
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.app.state.jobs.queue.join)
        for mock in [patch.object(foul, "availability", return_value={"available": True}),
                     patch.object(incidents, "model_for", return_value=PixelStub())]:
            mock.start()
            self.addCleanup(mock.stop)
        path = Path(temp.name) / "pattern.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
        for i in range(480):
            writer.write(np.full((48, 64, 3), 230 if 180 <= i < 240 else 15, dtype=np.uint8))
        writer.release()
        self.data = path.read_bytes()
        self.headers = {"X-Authorised": "true", "X-Video-Name": "Generated%20pattern.avi"}
        upload = self.client.put("/api/videos/match", headers=self.headers, content=self.data)
        self.assertEqual(upload.status_code, 201, upload.text)
        self.video = upload.json()
        self.vid = self.video["id"]

    def submit(self, vid=None):
        result = self.client.post("/api/scans", json=dict(video_id=vid or self.vid, title="Generated window test"))
        self.assertEqual(result.status_code, 202, result.text)
        return result.json()["id"]

    def test_streamed_upload_is_bounded_and_authorised(self):
        self.assertEqual(self.video["name"], "Generated pattern.avi")
        self.assertEqual(self.video["sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(self.client.get("/api/config").json()["max_match_mb"], 2)
        for headers, expected in [({"X-Video-Name": "x.mp4"}, 422), ({**self.headers, "X-Video-Name": "x.exe"}, 415)]:
            self.assertEqual(self.client.put("/api/videos/match", headers=headers, content=self.data).status_code, expected)
        for body in [b"x" * (2**21 + 1), iter([b"x" * 2**20] * 3)]:
            self.assertEqual(self.client.put("/api/videos/match", headers=self.headers, content=body).status_code, 413)
        self.assertEqual(len(list(self.app.state.store.videos.iterdir())), 1)

    def test_automatic_spot_local_preview_export_and_manual_handoff(self):
        jid = self.submit()
        job = wait(self.client, jid, timeout=30)
        self.assertEqual(job["status"], "succeeded", job)
        self.assertEqual(job["type"], "foul_scan")
        self.assertEqual(set(job["stages"].values()), {"done"})
        url = f"/api/scans/{jid}"
        result = self.client.get(url).json()
        self.assertEqual(result["candidate_indices"], [6])
        row = result["windows"][6]
        self.assertEqual((row["start_s"], row["time_s"], row["end_s"]), (9, 10.5, 12))
        self.assertEqual((row["start"], row["end"], row["rank"], row["foul_votes"]), (180, 239, 1, 4))
        self.assertEqual(len(result["windows"]), 15)
        self.assertEqual(result["coverage"]["covered_frames"], 480)
        self.assertNotIn(str(self.settings.data_dir), str(result))
        self.assertIn("attachment", self.client.get(url + "?download=true").headers["content-disposition"])
        for table, count in [("windows", 15), ("candidates", 1)]:
            export = self.client.get(url + "/export/" + table)
            rows = list(csv.DictReader(io.StringIO(export.text)))
            self.assertEqual(len(rows), count)
            self.assertEqual(float(next(r for r in rows if r["rank"] == "1")["foul_score"]), row["foul_score"])
        self.assertEqual(self.client.get(url + "/export/private").status_code, 422)
        self.assertEqual(self.client.get(url + "/windows/-1/preview").status_code, 404)
        self.assertEqual(self.client.get(url + "/windows/15/preview").status_code, 404)
        preview = self.client.get(url + "/windows/6/preview")
        self.assertEqual(preview.status_code, 200)
        clip = self.settings.data_dir / "excerpt.mp4"
        clip.write_bytes(preview.content)
        cap = cv2.VideoCapture(str(clip))
        try:
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS), 7, delta=.1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 70)
            self.assertGreater(cap.read()[1].mean(), 210)
        finally:
            cap.release()
        self.assertFalse((self.app.state.store.video_dir(self.vid) / "preview.mp4").exists())
        self.assertEqual(self.client.get(f"/api/incidents/{jid}").status_code, 400)
        manual = self.client.post("/api/incidents", json=dict(views=[dict(video_id=self.vid, start=row["start"], end=row["end"])]))
        mid = manual.json()["id"]
        self.assertEqual(wait(self.client, mid)["status"], "succeeded")
        self.assertEqual(self.client.get("/api/incidents/" + mid).json()["foul_score"], row["foul_score"])
        self.assertEqual(self.client.get("/api/scans/" + mid).status_code, 400)
        with TestClient(create_app(self.settings)) as restarted:
            self.assertEqual(restarted.get(url).json(), result)
            self.assertIn(jid, restarted.delete("/api/videos/" + self.vid).json()["analyses_deleted"])
            self.assertEqual(restarted.get(url).status_code, 404)

    def test_bad_requests_and_missing_assets_are_never_queued(self):
        for body, status in [({"video_id": "../video.avi"}, 422), ({"video_id": "000000000000"}, 404),
                             ({"video_id": self.vid, "threshold": .1}, 422), ({"video_id": self.vid, "stride": 0}, 422)]:
            self.assertEqual(self.client.post("/api/scans", json=body).status_code, status)
        with patch.object(foul, "availability", return_value=dict(available=False, issues=["Missing model"])):
            self.assertEqual(self.client.post("/api/scans", json=dict(video_id=self.vid)).status_code, 503)
        meta = self.app.state.store.video_dir(self.vid) / "meta.json"
        write_json(meta, dict(read_json(meta), authorisation_acknowledged=False))
        self.assertEqual(self.client.post("/api/scans", json=dict(video_id=self.vid)).status_code, 403)
        self.assertFalse(self.client.get("/api/jobs").json())

    def test_early_eof_or_changed_bytes_cannot_publish_a_partial_scan(self):
        meta = self.app.state.store.video_dir(self.vid) / "meta.json"
        write_json(meta, dict(self.video, frames=500))
        job = wait(self.client, self.submit())
        self.assertEqual(job["status"], "failed")
        self.assertIn("480 of 500", job["error"])
        write_json(meta, self.video)
        self.app.state.store.video_path(self.vid).write_bytes(b"changed")
        jid = self.submit()
        self.assertIn("changed", wait(self.client, jid)["error"])
        self.assertEqual(self.client.get(f"/api/scans/{jid}").status_code, 409)
        self.assertEqual(self.client.get(f"/api/scans/{jid}/export/candidates").status_code, 409)

    def test_cancel_and_retry_create_independent_jobs(self):
        started, release = threading.Event(), threading.Event()

        def pause(rgb):
            started.set()
            release.wait(10)
            return torch.ones(512)

        with patch.object(PixelStub, "feature", side_effect=pause):
            jid = self.submit()
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(self.client.delete("/api/videos/" + self.vid).status_code, 409)
                self.assertEqual(self.client.get(f"/api/scans/{jid}").status_code, 409)
                self.client.post(f"/api/jobs/{jid}/cancel")
            finally:
                release.set()
            self.assertEqual(wait(self.client, jid)["status"], "cancelled")
        retried = self.client.post(f"/api/jobs/{jid}/retry").json()
        self.assertEqual(retried["retry_of"], jid)
        self.assertEqual(wait(self.client, retried["id"])["status"], "succeeded")
        self.assertEqual(self.client.get(f"/api/scans/{jid}").status_code, 409)

    def test_synthetic_demo_remains_a_diagnostic(self):
        demo = self.client.post("/api/demo/synthetic", json={"frames": 90}).json()
        jid = self.submit(demo["id"])
        self.assertEqual(wait(self.client, jid)["status"], "succeeded")
        scan = self.client.get(f"/api/scans/{jid}").json()
        self.assertTrue(scan["synthetic"])
        self.assertEqual(scan["candidate_indices"], [])
        self.assertTrue(all(w["reason"] == "synthetic" for w in scan["windows"]))
