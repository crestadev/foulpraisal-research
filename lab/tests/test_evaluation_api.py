"""Exercise the evaluation queue with generated files and controlled predictions only."""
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
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import evaluation, foul, spotting
from service.api import evaluations, incidents, scans
from service.api.app import create_app
from service.api.store import Settings, read_json, write_json
from test_api import wait
from test_evaluation import fixture
from verify_evaluation import verify


def simulated_provenance():
    replay = foul.reference()
    keys = [f"using_models/foul/ensemble/seed_{seed}_best.pt" for seed in replay.SEEDS]
    inventory = foul.inventory()
    return dict(model="V7c", dtype="float32", backbone_sha256=foul.BACKBONE_SHA256,
                model_source_lf_sha256=replay.MODEL_HASH, checkpoints={k: inventory[k] for k in keys})


def simulated_scan(store, video_id, control):
    meta = store.video_meta(video_id)
    windows = [dict(index=i, start_s=i * 3, time_s=i * 3 + 1.5, end_s=i * 3 + 3, segment=0, start=i * 18,
                    end=i * 18 + 17, foul_score=.8 if i in (10, 960, 1500) else .1) for i in range(1900)]
    return dict(video_id=video_id, sha256=meta["sha256"], rule=spotting.RULE, synthetic=False,
                provenance=simulated_provenance(), windows=windows, candidate_indices=[10, 960, 1500],
                coverage=dict(duration_s=5700, frames=34200, covered_frames=34200, gaps=[], skipped=[]))


class EvaluationAPI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = Settings(Path(tmp.name), 64, "127.0.0.1", 8765)
        self.app = create_app(self.settings)
        self.store = self.app.state.store
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.app.state.jobs.queue.join)
        ready = patch.object(foul, "availability", return_value=dict(available=True))
        ready.start()
        self.addCleanup(ready.stop)
        self.data = fixture([30, 3010], [])
        for match in self.data["matches"]:
            folder = self.store.videos / match["video_id"]
            folder.mkdir()
            contents = match["match_id"].encode()
            (folder / "source.avi").write_bytes(contents)
            match["sha256"] = hashlib.sha256(contents).hexdigest()
            write_json(folder / "meta.json", dict(id=match["video_id"], source_kind="user_upload", frames=34200,
                       sha256=match["sha256"], authorisation_acknowledged=True, created="test", ext=".avi"))

    def submit(self):
        r = self.client.post("/api/evaluations", json=self.data)
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()["id"]

    def test_locked_private_cohort_pooled_events_exports_restart_and_deletion(self):
        self.assertEqual(self.client.get("/api/evaluations/protocol").json()["primary_tolerance_s"], 3)
        with patch.object(scans, "scan_recording", side_effect=simulated_scan) as scanner:
            jid = self.submit()
            job = wait(self.client, jid)
            self.assertEqual(job["status"], "succeeded", job)
            self.assertEqual(scanner.call_count, 2)
        self.assertNotIn("events", str(job["config"]))
        path = self.store.job_dir(jid)
        self.assertEqual(job["config"]["cohort_sha256"], evaluations.digest(read_json(path / "cohort.json")))
        url = "/api/evaluations/" + jid
        report = self.client.get(url).json()
        self.assertEqual(report["registration"], job["config"])
        for record in report["recordings"]:
            scan = read_json(path / ("scan-" + record["video_id"] + ".json"))
            self.assertEqual(evaluations.digest(scan), record["scan_sha256"])
        m = report["primary"]
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["excluded_alerts"]), (1, 3, 1, 2))
        self.assertEqual(m["false_alerts_per_hour"], 1)
        self.assertEqual(len(report["intervals"]), 4)
        self.assertIn("attachment", self.client.get(url + "?download=true").headers["content-disposition"])
        for name, n in [("events", 5), ("matches", 2)]:
            table = self.client.get(url + "/export/" + name)
            self.assertEqual(len(list(csv.DictReader(io.StringIO(table.text)))), n)
        self.assertEqual(self.client.get(url + "/export/cohort").status_code, 422)
        self.assertEqual(self.client.get("/api/scans/" + jid).status_code, 400)
        self.assertEqual(self.client.post("/api/evaluations", json=self.data).status_code, 422)
        with TestClient(create_app(self.settings)) as restarted:
            self.assertEqual(restarted.get(url).json(), report)
            self.assertEqual(restarted.delete("/api/videos/" + self.data["matches"][1]["video_id"]).status_code, 200)
            self.assertEqual(restarted.get(url).status_code, 404)
            self.assertFalse(path.exists())

    def test_unverified_and_unregistered_inputs_fail_before_scoring(self):
        post = lambda body: self.client.post("/api/evaluations", json=body).status_code
        first = self.data["matches"][0]
        for override, status in [({"threshold": .1}, 422), ({"authorised": False}, 422),
                                 ({"matches": [dict(first, sha256="3" * 64)]}, 422),
                                 ({"matches": [dict(first, video_id="a" * 12)]}, 404)]:
            self.assertEqual(post({**self.data, **override}), status)
        path = self.store.video_dir(first["video_id"]) / "meta.json"
        meta = read_json(path)
        for change, status in [({"source_kind": "synthetic_demo"}, 422), ({"frames": 750}, 422),
                               ({"authorisation_acknowledged": False}, 403)]:
            write_json(path, {**meta, **change})
            self.assertEqual(post(self.data), status)
        write_json(path, meta)
        with patch.object(foul, "availability", return_value=dict(available=False, issues=["unavailable"])):
            self.assertEqual(post(self.data), 503)
        self.assertEqual(self.client.get("/api/jobs").json(), [])

    def test_replay_needs_no_inference_and_detects_edited_reports_scores_and_csv(self):
        with patch.object(scans, "scan_recording", side_effect=simulated_scan):
            jid = self.submit()
            job = wait(self.client, jid)
        directory = self.store.job_dir(jid)
        self.assertEqual(verify(directory, job["config"]["cohort_sha256"]), 2)
        with self.assertRaisesRegex(ValueError, "Registration"):
            verify(directory, "0" * 64)
        for name, error in [("events.csv", "CSV"), ("matches.csv", "CSV"), ("evaluation.json", "Recomputed"),
                            ("scan-000000000001.json", "Saved scan")]:
            path = directory / name
            original = path.read_bytes()
            if name.endswith(".csv"):
                path.write_bytes(original + b"extra\n")
            elif name == "evaluation.json":
                write_json(path, dict(read_json(path), intervals=None))
            else:
                write_json(path, dict(read_json(path), candidate_indices=[]))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                verify(directory)
            path.write_bytes(original)

    def test_prior_scan_of_reuploaded_bytes_disqualifies_match(self):
        match = self.data["matches"][0]
        vid = match["video_id"]
        alias = "a" * 12
        write_json(self.store.videos / alias / "meta.json", dict(self.store.video_meta(vid), id=alias))
        with patch.object(scans, "run_scan"):
            job = self.app.state.jobs.submit("foul_scan", alias, {})
            wait(self.client, job["id"])
        r = self.client.post("/api/evaluations", json=self.data)
        self.assertEqual(r.status_code, 422)
        self.assertIn("already submitted", r.text)

    def test_incomplete_or_wrong_scan_never_contributes(self):
        match = evaluation.Cohort(**self.data).matches[0]
        for fault in ["gap", "missing", "duration", "weights", "threshold", "demo"]:
            scan = simulated_scan(self.store, match.video_id, None)
            if fault == "gap":
                scan["coverage"]["gaps"] = [dict(from_s=50, to_s=51)]
            elif fault == "missing":
                del scan["windows"][1000]
            elif fault == "duration":
                scan["coverage"]["duration_s"] = 5699
            elif fault == "weights":
                scan["provenance"]["checkpoints"] = {}
            elif fault == "threshold":
                scan["rule"] = dict(spotting.RULE, threshold=.2)
            else:
                scan["synthetic"] = True
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                evaluations.check_scan(match, scan)
        scan = simulated_scan(self.store, match.video_id, None)
        scan["coverage"]["gaps"] = [dict(from_s=2750, to_s=2760)]
        evaluations.check_scan(match, scan)

    def test_partial_failure_is_hidden_and_changed_labels_block_retry(self):
        def fail_second(store, video_id, control):
            if video_id == self.data["matches"][1]["video_id"]:
                raise ValueError("incomplete second match")
            return simulated_scan(store, video_id, control)

        with patch.object(scans, "scan_recording", side_effect=fail_second):
            jid = self.submit()
            self.assertEqual(wait(self.client, jid)["status"], "failed")
        url = "/api/evaluations/" + jid
        self.assertEqual(self.client.get(url).status_code, 409)
        self.assertEqual(self.client.get(url + "/export/events").status_code, 409)
        path = self.store.job_dir(jid) / "cohort.json"
        original = read_json(path)
        write_json(path, dict(original, cohort_id="edited"))
        retry = "/api/jobs/" + jid + "/retry"
        self.assertEqual(self.client.post(retry).status_code, 409)
        write_json(path, original)
        with patch.object(scans, "scan_recording", side_effect=simulated_scan):
            new = self.client.post(retry).json()
            self.assertNotEqual(new["id"], jid)
            self.assertEqual(wait(self.client, new["id"])["status"], "succeeded")
        self.assertEqual(self.client.post(retry).status_code, 409)
        self.assertEqual(self.client.get(url).status_code, 409)

    def test_cancellation_locks_both_videos_and_never_publishes(self):
        entered, release = threading.Event(), threading.Event()

        def block(store, vid, control):
            entered.set()
            release.wait(5)
            control.check()

        with patch.object(scans, "scan_recording", side_effect=block):
            jid = self.submit()
            try:
                self.assertTrue(entered.wait(3))
                for m in self.data["matches"]:
                    self.assertEqual(self.client.delete("/api/videos/" + m["video_id"]).status_code, 409)
                self.client.post(f"/api/jobs/{jid}/cancel")
            finally:
                release.set()
            self.assertEqual(wait(self.client, jid)["status"], "cancelled")
            self.assertEqual(self.client.get("/api/evaluations/" + jid).status_code, 409)

    def test_full_duration_generated_video_runs_phase_four_planner_and_peak_filter(self):
        # Generate timestamps and pixels locally. Only window scoring is scripted.
        file = self.settings.data_dir / "duration.avi"
        writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"MJPG"), 6, (32, 24))
        self.assertTrue(writer.isOpened())
        frame = np.zeros((24, 32, 3), np.uint8)
        for _ in range(5700 * 6):
            writer.write(frame)
        writer.release()
        meta = self.client.put("/api/videos/match", headers={"X-Video-Name": "duration.avi", "X-Authorised": "true"},
                               content=file.read_bytes()).json()
        self.data["matches"] = [dict(self.data["matches"][0], video_id=meta["id"], sha256=meta["sha256"])]

        def scripted(model, path, windows, control):
            for w in windows:
                w.update(foul_score=.9 if w["time_s"] in (30, 2850, 4500) else .1)

        with patch.object(incidents, "model_for") as model, patch.object(spotting, "score_windows", side_effect=scripted):
            model.return_value.provenance = simulated_provenance()
            jid = self.submit()
            job = wait(self.client, jid)
            self.assertEqual(job["status"], "succeeded", job)
        report = self.client.get("/api/evaluations/" + jid).json()
        self.assertEqual(report["recordings"][0]["windows"], 3799)
        self.assertEqual(verify(self.store.job_dir(jid)), 1)
        self.assertIsNone(report["intervals"])
        self.assertEqual([report["primary"][k] for k in ("tp", "fp", "fn", "excluded_alerts")], [1, 1, 1, 1])
