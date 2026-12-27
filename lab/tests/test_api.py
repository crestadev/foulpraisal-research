import csv
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient

from service.api import store as store_mod
from service.api.app import create_app
from recalibrate_copy import recalibrated_copy

ROOT = Path(__file__).resolve().parents[2]


def tree_hash(*parts):
    h = hashlib.sha256()
    for part in parts:
        p = ROOT / part
        for f in sorted([p] if p.is_file() else p.rglob("*")):
            if f.is_file():
                h.update(f.relative_to(ROOT).as_posix().encode())
                h.update(f.read_bytes())
    return h.hexdigest()


def wait(client, job_id, timeout=420, until=("succeeded", "failed", "cancelled")):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in until:
            return job
        time.sleep(0.4)
    raise TimeoutError(job)


def wait_progress(client, job_id, stage, done, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["progress"]["stage"] == stage and job["progress"]["done"] >= done or job["status"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(0.1)
    raise TimeoutError(job)


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.research_before = tree_hash("results", "docs", "experiments", "README.md", "ROADMAP.md")
        cls.dir = tempfile.mkdtemp()
        cls.settings = store_mod.Settings(Path(cls.dir), 1, "127.0.0.1", 8765)
        cls.client = TestClient(create_app(cls.settings))
        cls.video = cls.client.post("/api/demo/synthetic", json={"frames": 120}).json()
        cls.job = cls.client.post("/api/jobs", json=dict(
            video_id=cls.video["id"], detector="scripted_synthetic", jersey=dict(recipe="digit_head", fold="4", arms=[1, 5]), annotate=True)).json()
        cls.done = wait(cls.client, cls.job["id"])

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    # ---------------------------------------------------------------- system
    def test_01_health_config_models(self):
        h = self.client.get("/api/health").json()
        self.assertEqual((h["status"], h["host"], h["single_worker"]), ("ok", "127.0.0.1", True))
        self.assertEqual(store_mod.load_settings().host, "127.0.0.1")
        c = self.client.get("/api/config").json()
        self.assertEqual(c["frame_budgets"], [1, 5, 25, "full"])
        self.assertEqual(c["decision_thresholds"]["low"], 0.35)
        m = self.client.get("/api/models").json()
        self.assertEqual(len(m["jersey"]), 10)
        self.assertEqual(len([r for r in m["jersey"] if r["fold"]]), 9)
        digit = next(r for r in m["jersey"] if r["label"] == "digit_head/fold-4")
        self.assertTrue(digit["available"])
        self.assertIn("fitted on tracklets from matches 6, 9", digit["fitting_exposure"])
        self.assertIsNotNone(digit["published_evidence"])
        self.assertTrue(self.client.get("/api/models", params={"verify": True}).json()["jersey"][1]["hash_verified"] in (True, None))

    # ---------------------------------------------------------------- upload
    def test_02_upload_validation(self):
        c = self.client
        self.assertEqual(c.post("/api/videos", files={"file": ("x.exe", b"abc")}, data={"authorised": "true"}).status_code, 415)
        self.assertEqual(c.post("/api/videos", files={"file": ("x.mp4", b"abc")}, data={"authorised": "false"}).status_code, 422)
        self.assertEqual(c.post("/api/videos", files={"file": ("x.mp4", b"not a video")}, data={"authorised": "true"}).status_code, 422)
        self.assertEqual(c.post("/api/videos", files={"file": ("big.mp4", b"0" * (2 * 2 ** 20))}, data={"authorised": "true"}).status_code, 413)
        import cv2
        import numpy as np
        tiny = Path(self.dir) / "tiny.avi"
        w = cv2.VideoWriter(str(tiny), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        for i in range(20):
            w.write(np.full((48, 64, 3), i * 10, np.uint8))
        w.release()
        self.assertLess(tiny.stat().st_size, 2 ** 20)
        ok = c.post("/api/videos", files={"file": ("clip.avi", tiny.read_bytes())}, data={"authorised": "true"})
        self.assertEqual(ok.status_code, 201)
        meta = ok.json()
        self.assertEqual((meta["source_kind"], meta["frames"], meta["width"]), ("user_upload", 20, 64))
        self.assertTrue(meta["authorisation_acknowledged"])
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=meta["id"], detector="scripted_synthetic")).status_code, 422)
        self.assertEqual(c.delete(f"/api/videos/{meta['id']}").status_code, 200)
        self.assertEqual(c.get(f"/api/videos/{meta['id']}").status_code, 404)
        self.assertGreaterEqual(len(c.get("/api/videos").json()), 1)

    def test_03_job_validation_and_unknown_ids(self):
        c, v = self.client, self.video["id"]
        self.assertEqual(c.post("/api/jobs", json=dict(video_id="000000000000")).status_code, 404)
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=v, jersey=dict(recipe="digit_head"))).status_code, 422)
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=v, jersey=dict(recipe="digit_head", fold="5"))).status_code, 422)
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=v, jersey=dict(recipe="digit_head", fold="4", arms=[3]))).status_code, 422)
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=v, jersey=dict(recipe="historical", fold="4"))).status_code, 422)
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=v, layers=["sparkles"])).status_code, 422)
        self.assertEqual(c.post("/api/jobs", json=dict(video_id=v, player_conf=3)).status_code, 422)
        self.assertEqual(c.get("/api/jobs/ffffffffffff").status_code, 404)
        self.assertEqual(c.get("/api/jobs/not-an-id").status_code, 404)
        self.assertEqual(c.get(f"/api/videos/{v}/frame", params={"index": 99999}).status_code, 404)
        frame = c.get(f"/api/videos/{v}/frame", params={"index": 3})
        self.assertEqual((frame.status_code, frame.headers["content-type"]), (200, "image/jpeg"))
        self.assertTrue(frame.content.startswith(b"\xff\xd8"))
        self.assertEqual(c.get(f"/api/videos/{v}/file").headers["content-type"], "video/mp4")

    # ---------------------------------------------------------------- results
    def test_04_report_keeps_null_measurements_null(self):
        self.assertEqual(self.done["status"], "succeeded", self.done)
        self.assertTrue(all(s in ("done", "skipped") for s in self.done["stages"].values()))
        r = self.client.get(f"/api/jobs/{self.job['id']}/report").json()
        rep, prov = r["report"], r["provenance"]
        self.assertEqual(rep["calibration"]["mode"], "uncalibrated")
        self.assertFalse(rep["has_movement_data"])
        self.assertGreater(rep["motion_coverage"]["observations"], 0)
        self.assertEqual(rep["motion_coverage"]["speeds"], 0)
        self.assertEqual(rep["motion_coverage"]["distances"], 0)
        for p in rep["players"].values():
            self.assertIsNone(p["observed_distance_m"])
            self.assertIsNone(p["max_speed_kmh"])
            self.assertIsNone(p["sprints"])
        self.assertEqual(rep["ball_control"]["unknown"], 100.0)
        self.assertEqual(prov["detector"]["kind"], "scripted_synthetic")
        self.assertTrue(prov["label"].startswith("SCRIPTED SYNTHETIC"))
        self.assertEqual(prov["appearance"]["kind"], "model")
        self.assertEqual(prov["jersey"]["recipe"], "digit_head")

    def test_05_calibration_copy_preserves_raw_records_and_counts_real_measurements(self):
        store = store_mod.Store(self.settings)
        job_id = self.job["id"]
        source = store.job_dir(job_id)
        before = {p: store_mod.sha256_file(p) for p in source.rglob("*") if p.is_file()}
        new_id = recalibrated_copy(store, job_id, self.video["demo_calibration"])
        self.assertNotEqual(new_id, job_id)
        self.assertEqual(before, {p: store_mod.sha256_file(p) for p in source.rglob("*") if p.is_file()})
        out = store.job_dir(new_id) / "out"
        # The offline tool writes a new record. The Lab discovers it at startup.
        with TestClient(create_app(self.settings)) as restarted:
            meta = restarted.get(f"/api/jobs/{new_id}").json()
        self.assertEqual(meta["derived_from"], job_id)
        self.assertTrue(meta["freshness"]["report_matches_calibration"])
        self.assertFalse(store_mod.read_json(out / "manifest.json")["processing"]["models_run"])
        self.assertEqual(store_mod.read_json(out / "manifest.json")["stages"]["movement"], "robust_spline_v1")
        self.assertEqual(store_mod.read_json(out / "report.json")["movement_limits"]["estimator"], "robust_spline_v1")
        for p in (out / "raw").iterdir():
            self.assertEqual(store_mod.sha256_file(p), before[source / "out" / "raw" / p.name])
        counts = store_mod.read_json(out / "report.json")["motion_coverage"]
        # tracks.csv includes untrusted observations too, unlike the projection export.
        with (out / "tracks.csv").open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["class"] in ("player", "goalkeeper")]
        self.assertEqual(counts["observations"], len(rows))
        self.assertGreater(counts["speeds"], 0)
        for key, field in [("speeds", "speed_kmh"), ("distances", "cumulative_distance_m")]:
            self.assertEqual(counts[key], sum(bool(row[field]) for row in rows))
        self.assertEqual(counts["extrapolated"], sum(r["projection_status"] == "extrapolated" for r in rows))

    def test_05_invalid_calibration_copy_leaves_no_partial_job(self):
        store = store_mod.Store(self.settings)
        before = set(store.jobs.iterdir())
        with self.assertRaisesRegex(ValueError, "shot ID"):
            recalibrated_copy(store, self.job["id"], {"999": self.video["demo_calibration"]["0"]})
        with self.assertRaisesRegex(ValueError, "supplied calibration"):
            recalibrated_copy(store, self.job["id"], {"0": {}})
        from unittest.mock import patch
        with patch("service.api.jobs.sha256_file", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "changed recording"):
                recalibrated_copy(store, self.job["id"], self.video["demo_calibration"])
        with patch("service.api.jobs.sha256_file", side_effect=[self.video["sha256"], "changed"]):
            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                recalibrated_copy(store, self.job["id"], self.video["demo_calibration"])
        self.assertEqual(set(store.jobs.iterdir()), before)

    def test_05_refinement_reuses_checked_records_without_replacing_its_source(self):
        from unittest.mock import patch
        store = store_mod.Store(self.settings)
        self.assertEqual(self.client.post(f"/api/jobs/{self.job['id']}/refine-geometry").status_code, 409)
        original = recalibrated_copy(store, self.job["id"], self.video["demo_calibration"])
        folder = store.job_dir(original)
        before = {p: store_mod.sha256_file(p) for p in folder.rglob("*") if p.is_file()}
        with TestClient(create_app(self.settings)) as client, patch("service.api.jobs.build_detector", side_effect=AssertionError):
            response = client.post(f"/api/jobs/{original}/refine-geometry")
            self.assertEqual(response.status_code, 202, response.text)
            job = wait(client, response.json()["id"])
            self.assertEqual(job["status"], "succeeded", job.get("error"))
            self.assertTrue(job["freshness"]["annotated"]["fresh"])
            self.assertEqual(job["derived_from"], original)
            for stage in ("timeline", "detect_and_track", "jersey"):
                self.assertEqual(job["stages"][stage], "skipped")
            url = f"/api/jobs/{job['id']}"
            self.assertEqual(client.post(url+"/refine-geometry").status_code, 409)
            result = client.get(url+"/report").json()
            self.assertFalse(result["manifest"]["processing"]["models_run"])
            self.assertEqual(result["report"]["geometry"]["method"], "paint_and_boot_v1")
            out = store.job_dir(job["id"]) / "out"
            for p in (folder / "out/raw").iterdir():
                self.assertEqual(store_mod.sha256_file(out / "raw" / p.name), before[p])
            self.assertEqual(client.post(url+"/reanalyse").json()["report"]["geometry"], result["report"]["geometry"])
            hashes = {p: store_mod.sha256_file(p) for p in out.rglob("*") if p.is_file()}
            response = client.post(url+"/correct-pan")
            self.assertEqual(response.status_code, 202, response.text)
            corrected = wait(client, response.json()["id"])
            self.assertEqual(corrected["status"], "succeeded", corrected.get("error"))
            self.assertEqual(corrected["derived_from"], job["id"])
            self.assertTrue(corrected["freshness"]["annotated"]["fresh"])
            directory = store.job_dir(corrected["id"])
            self.assertTrue((directory / "out/raw/pan.json").is_file())
            for p in (out / "raw").iterdir():
                self.assertEqual(store_mod.sha256_file(directory / "out/raw" / p.name), hashes[p])
            self.assertEqual(hashes, {p: store_mod.sha256_file(p) for p in out.rglob("*") if p.is_file()})
            child = f"/api/jobs/{corrected['id']}"
            for action in ("/correct-pan", "/refine-geometry"):
                self.assertEqual(client.post(child+action).status_code, 409)
            saved = client.get(child+"/report").json()
            self.assertEqual(saved["report"]["geometry"], result["report"]["geometry"])
            self.assertEqual(saved["manifest"]["pan_correction"]["source_job"], job["id"])
            self.assertFalse(saved["manifest"]["processing"]["models_run"])
            self.assertEqual(saved["report"]["pan"]["method"], "pitch_pan_v1")
            self.assertEqual(client.post(child+"/reanalyse").json()["report"]["pan"], saved["report"]["pan"])
            self.assertEqual(client.post(url+"/refine-touchline").status_code, 409)
            original_hashes = {p: store_mod.sha256_file(p) for p in directory.rglob("*") if p.is_file()}
            response = client.post(child+"/refine-touchline")
            self.assertEqual(response.status_code, 202, response.text)
            edge = wait(client, response.json()["id"])
            self.assertEqual(edge["status"], "succeeded", edge.get("error"))
            self.assertTrue(edge["freshness"]["annotated"]["fresh"])
            self.assertEqual(edge["derived_from"], corrected["id"])
            edge_dir = store.job_dir(edge["id"])
            self.assertTrue((edge_dir / "out/raw/touchline.json").is_file())
            for p in (directory / "out/raw").iterdir():
                self.assertEqual(store_mod.sha256_file(edge_dir / "out/raw" / p.name), original_hashes[p])
            self.assertEqual(original_hashes, {p: store_mod.sha256_file(p) for p in directory.rglob("*") if p.is_file()})
            path = f"/api/jobs/{edge['id']}"
            for action in ("/correct-pan", "/refine-geometry", "/refine-touchline"):
                self.assertEqual(client.post(path+action).status_code, 409)
            final = client.get(path+"/report").json()
            self.assertFalse(final["manifest"]["processing"]["models_run"])
            self.assertIn("pan", final["manifest"]["touchline_correction"]["reused"])
            self.assertEqual(final["manifest"]["pan_correction"], saved["manifest"]["pan_correction"])
            self.assertEqual(final["report"]["pan"]["touchline"]["method"], "far_touchline_v1")
            self.assertEqual(client.post(path+"/reanalyse").json()["report"]["pan"], final["report"]["pan"])
        self.assertEqual(before, {p: store_mod.sha256_file(p) for p in folder.rglob("*") if p.is_file()})

    def test_05_raw_inspector_pagination(self):
        j = self.job["id"]
        first = self.client.get(f"/api/jobs/{j}/raw/frames", params={"offset": 0, "limit": 10}).json()
        self.assertEqual((first["total"], len(first["items"])), (120, 10))
        second = self.client.get(f"/api/jobs/{j}/raw/frames", params={"offset": 10, "limit": 10}).json()
        self.assertEqual([i["frame"] for i in second["items"]], list(range(10, 20)))
        tail = self.client.get(f"/api/jobs/{j}/raw/frames", params={"offset": 115, "limit": 50}).json()
        self.assertEqual(len(tail["items"]), 5)
        beyond = self.client.get(f"/api/jobs/{j}/raw/frames", params={"offset": 500}).json()
        self.assertEqual(beyond["items"], [])
        item = second["items"][0]
        for key in ("detections", "tracks", "camera", "t"):
            self.assertIn(key, item)
        t = item["tracks"][0]
        for key in ("team", "projection", "jersey", "appearance_cosine", "frame_class"):
            self.assertIn(key, t)
        self.assertEqual(t["projection"]["status"], "segment_not_calibrated")
        self.assertIsNone(t["projection"]["x_m"])
        self.assertIn("5", t["jersey"])
        self.assertIn(t["jersey"]["5"]["status"], ("number", "abstain", "unreadable"))
        self.assertEqual(self.client.get(f"/api/jobs/{j}/raw/frames", params={"limit": 0}).status_code, 422)
        self.assertEqual(self.client.get(f"/api/jobs/{j}/raw/frames", params={"limit": 999}).status_code, 422)
        self.assertEqual(self.client.get(f"/api/jobs/{j}/raw/movement").json()["total"], 0)

    def assert_current_checksums(self):
        out = self.settings.data_dir / "jobs" / self.job["id"] / "out"
        actual = {p.relative_to(out).as_posix(): store_mod.sha256_file(p)
                  for p in out.rglob("*") if p.is_file() and p.name != "checksums.json"}
        self.assertEqual(store_mod.read_json(out / "checksums.json"), actual)

    def test_06_calibration_reanalysis_and_annotation_freshness(self):
        c, j = self.client, self.job["id"]
        cal = c.get(f"/api/jobs/{j}/calibration").json()
        self.assertEqual(len(cal["segments"]), 1)
        self.assertIn("physical accuracy", cal["statement"])
        payload = cal["demo_payloads"]["0"]
        fresh = c.get(f"/api/jobs/{j}").json()["freshness"]
        self.assertTrue(fresh["annotated"]["fresh"])
        self.assert_current_checksums()

        bad = dict(image_points=[[0, 10], [30, 10], [60, 10], [90, 10]], pitch_points=[[0, 10], [30, 10], [60, 10], [90, 10]])
        self.assertEqual(c.post("/api/calibration/preview", json=bad).json()["code"], "collinear_image_points")
        self.assertEqual(c.put(f"/api/jobs/{j}/calibration/0", json=bad).status_code, 422)
        self.assertEqual(c.put(f"/api/jobs/{j}/calibration/7", json=payload).status_code, 404)

        preview = c.post("/api/calibration/preview", json=dict(payload, probe_points=[[320, 200], [5, 5], [700, 40]])).json()
        self.assertTrue(preview["ok"])
        self.assertFalse(preview["assessment"]["physical_accuracy_established"])
        self.assertEqual(len(preview["per_point"]), 6)
        self.assertEqual(preview["probes"][0]["status"], "ok")
        self.assertIn(preview["probes"][1]["status"], ("extrapolated", "outside_pitch", "behind_horizon"))
        if preview["probes"][1]["status"] != "extrapolated":
            self.assertIsNone(preview["probes"][1]["x_m"])
        four = c.post("/api/calibration/preview", json=dict(image_points=payload["image_points"][:4], pitch_points=payload["pitch_points"][:4])).json()
        self.assertEqual(four["assessment"]["consistency_grade"], "unassessed")
        custom = c.post("/api/calibration/preview", json=dict(payload, court_length=100, court_width=64)).json()
        self.assertEqual(custom["calibration"]["pitch"]["length"], 100)

        saved = c.put(f"/api/jobs/{j}/calibration/0", json=payload).json()
        self.assertTrue(saved["saved"] and saved["reanalysis_needed"])
        stale = c.get(f"/api/jobs/{j}").json()["freshness"]
        self.assertFalse(stale["annotated"]["fresh"])
        self.assertIn("calibration changed", stale["annotated"]["stale_reason"])
        self.assertFalse(stale["report_matches_calibration"])
        self.assertEqual(c.post(f"/api/jobs/{j}/annotate").status_code, 409)
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/players.csv").status_code, 409)
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/raw-frames.jsonl").status_code, 200)

        before = (c.get(f"/api/jobs/{j}/raw/frames", params={"limit": 1}).json())
        re = c.post(f"/api/jobs/{j}/reanalyse").json()
        self.assertFalse(re["models_run"])
        rep = re["report"]
        self.assertEqual(rep["calibration"]["mode"], "calibrated")
        measured = [p for p in rep["players"].values() if p["status"] == "measured"]
        self.assertGreaterEqual(len(measured), 6)
        self.assertTrue(all(p["observed_distance_m"] > 0 and p["distance_scope"] == "observed_valid" for p in measured))
        self.assertTrue(re["freshness"]["report_matches_calibration"])
        self.assertEqual(c.get(f"/api/jobs/{j}/report").json()["provenance"]["calibration"], "calibrated")
        self.assertFalse(re["freshness"]["annotated"]["fresh"])
        self.assert_current_checksums()
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/annotated.mp4").status_code, 409)
        after = c.get(f"/api/jobs/{j}/raw/frames", params={"limit": 1}).json()
        self.assertEqual(before["items"][0]["detections"], after["items"][0]["detections"])  # raw inference untouched
        self.assertIsNotNone(after["items"][0]["tracks"][0]["projection"]["x_m"])

        old = c.get(f"/api/jobs/{j}/annotated")
        self.assertEqual((old.status_code, old.headers["x-annotated-fresh"]), (200, "false"))
        arts = {a["name"]: a for a in c.get(f"/api/jobs/{j}/artifacts").json()}
        self.assertTrue(arts["annotated.mp4"]["stale"])
        self.assertFalse(arts["report.json"]["stale"])

        mv = c.get(f"/api/jobs/{j}/raw/movement", params={"offset": 0, "limit": 20}).json()
        self.assertGreater(mv["total"], 20)
        self.assertEqual(len(mv["items"]), 20)
        tid = mv["items"][0]["track_id"]
        one = c.get(f"/api/jobs/{j}/raw/movement", params={"track_id": tid, "limit": 5}).json()
        self.assertTrue(all(i["track_id"] == tid for i in one["items"]))

        regen = c.post(f"/api/jobs/{j}/annotate", json={"layers": ["boxes", "ids", "projection", "camera"]}).json()
        self.assertEqual(wait(c, regen["id"])["status"], "succeeded")
        new = c.get(f"/api/jobs/{j}/annotated")
        self.assertEqual(new.headers["x-annotated-fresh"], "true")
        self.assert_current_checksums()
        self.assertEqual(c.get(f"/api/jobs/{j}").json()["freshness"]["annotated"]["layers"], ["boxes", "ids", "projection", "camera"])

        same = c.post(f"/api/jobs/{j}/reanalyse").json()["freshness"]
        self.assertTrue(same["report_matches_calibration"])
        self.assertFalse(same["annotated"]["fresh"])
        self.assertNotEqual(same["report_revision"], re["freshness"]["report_revision"])
        c.delete(f"/api/jobs/{j}/calibration/0")
        self.assertFalse(c.get(f"/api/jobs/{j}").json()["freshness"]["annotated"]["fresh"])
        self.assertEqual(c.post(f"/api/jobs/{j}/reanalyse").json()["report"]["calibration"]["mode"], "uncalibrated")
        c.put(f"/api/jobs/{j}/calibration/0", json=payload)
        c.post(f"/api/jobs/{j}/reanalyse")

    def test_07_artifacts_and_downloads(self):
        c, j = self.client, self.job["id"]
        names = {a["name"] for a in c.get(f"/api/jobs/{j}/artifacts").json()}
        for n in ("report.json", "manifest.json", "players.csv", "tracks.csv", "camera.csv", "detections.csv", "movement_observations.csv", "trajectories.csv",
                  "jersey_advisory.csv", "annotated.mp4", "raw-frames.jsonl"):
            self.assertIn(n, names)
        rep = c.get(f"/api/jobs/{j}/artifacts/report.json")
        self.assertEqual(rep.status_code, 200)
        self.assertIn("player_table", json.loads(rep.text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x))))
        csv = c.get(f"/api/jobs/{j}/artifacts/players.csv").text.splitlines()
        self.assertTrue(csv[0].startswith("player_id,team,status"))
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/raw-frames.jsonl").text.count("\n"), 120)
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/nope.csv").status_code, 404)
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/..%2Fjob.json").status_code, 404)
        self.assertEqual(c.get(f"/api/jobs/{j}/artifacts/..\\job.json").status_code, 404)

    # ---------------------------------------------------------------- experiments
    def test_08_experiment_laboratory(self):
        c, j = self.client, self.job["id"]
        bad = c.post(f"/api/jobs/{j}/experiments", json=dict(models=[dict(recipe="digit_head", fold="9"), dict(recipe="whole_number")]))
        self.assertEqual(bad.status_code, 422)
        exp = c.post(f"/api/jobs/{j}/experiments", json=dict(models=[dict(recipe="digit_head", fold="6"), dict(recipe="whole_number", fold="6"),
                                                                    dict(recipe="colour_augmented_digit_head", fold="6")], arms=[1, 5])).json()
        self.assertEqual(wait(c, exp["id"])["status"], "succeeded")
        r = c.get(f"/api/experiments/{exp['id']}").json()["result"]
        self.assertIsNone(r["accuracy"])
        self.assertIn("No ground-truth", r["accuracy_note"])
        self.assertEqual(len(r["models"]), 3)
        for m in r["models"]:
            self.assertEqual(len(m["model"]["checkpoint_sha256"]), 64)
            self.assertIn("fitted on tracklets", m["model"]["fitting_exposure"])
            self.assertGreater(m["model_seconds"], 0)
            self.assertIsNotNone(m["published_evidence"])
        self.assertEqual(len(r["pairwise_agreement"]), 3)
        self.assertEqual(set(r["comparisons"]), {"1", "5"})
        for m in r["models"]:
            unique = sum(len(set().union(*(a.get("frame_positions", []) for a in t["arms"].values()))) for t in m["tracks"].values())
            self.assertGreater(unique, 0)
            self.assertEqual(m["crops_scored"], unique)
        self.assertEqual(r["comparisons"]["5"]["compared_tracks"], 8)
        self.assertEqual(r["data_source"]["detector"]["kind"], "scripted_synthetic")
        self.assertIsInstance(r["disagreements"], list)

    # ---------------------------------------------------------------- job management
    def test_09_cancel_retry_and_failure(self):
        c = self.client
        long = c.post("/api/demo/synthetic", json={"frames": 300}).json()
        a = c.post("/api/jobs", json=dict(video_id=long["id"], detector="scripted_synthetic", annotate=False)).json()
        b = c.post("/api/jobs", json=dict(video_id=long["id"], detector="scripted_synthetic", annotate=False)).json()
        self.assertEqual(c.post(f"/api/jobs/{b['id']}/cancel").json()["status"], "cancelled")  # queued behind a
        self.assertEqual(wait_progress(c, a["id"], "detect_and_track", 5)["status"], "running")
        self.assertEqual(c.post(f"/api/jobs/{a['id']}/cancel").json()["cancel_requested"], True)
        done = wait(c, a["id"])
        self.assertEqual(done["status"], "cancelled")
        self.assertFalse((self.settings.data_dir / "jobs" / a["id"] / "out").exists())
        self.assertEqual(c.get(f"/api/jobs/{a['id']}/report").status_code, 409)
        retry = c.post(f"/api/jobs/{a['id']}/retry").json()
        self.assertEqual((retry["retry_of"], retry["attempt"]), (a["id"], 2))
        self.assertEqual(c.post(f"/api/jobs/{self.job['id']}/retry").status_code, 409)
        c.post(f"/api/jobs/{retry['id']}/cancel")
        self.assertEqual(wait(c, retry["id"])["status"], "cancelled")

        meta_path = self.settings.data_dir / "videos" / long["id"] / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.update(source_kind="user_upload", authorisation_acknowledged=False)
        meta_path.write_text(json.dumps(meta))
        bad = c.post("/api/jobs", json=dict(video_id=long["id"], annotate=False)).json()
        failed = wait(c, bad["id"])
        self.assertEqual(failed["status"], "failed")
        self.assertIn("authorisation", failed["error"])
        self.assertEqual(c.post(f"/api/jobs/{bad['id']}/retry").json()["attempt"], 2)
        self.assertEqual(c.delete(f"/api/videos/{long['id']}").status_code in (200, 409), True)

    # ---------------------------------------------------------------- research records
    def test_10_research_records_are_read_only_and_safe(self):
        c = self.client
        docs = c.get("/api/research/documents").json()
        ids = {d["id"] for d in docs}
        self.assertIn("docs/manuscripts/jersey-cross-match.md", ids)
        text = c.get("/api/research/document", params={"id": "docs/manuscripts/jersey-cross-match.md"}).json()["text"]
        self.assertEqual(text, (ROOT / "docs/manuscripts/jersey-cross-match.md").read_text(encoding="utf-8"))
        for bad in ("../lab/requirements.txt", "lab/requirements.txt", "..\\README.md", "results/jersey-lomo-001/fold-4.json", "C:/Windows/win.ini"):
            self.assertEqual(c.get("/api/research/document", params={"id": bad}).status_code, 404, bad)
            self.assertEqual(c.get("/api/research/figure", params={"id": bad}).status_code, 404, bad)
        figs = c.get("/api/research/figures").json()
        self.assertGreater(len(figs), 3)
        img = c.get("/api/research/figure", params={"id": figs[0]["id"]})
        self.assertEqual(img.status_code, 200)
        b = c.get("/api/research/benchmarks").json()
        self.assertEqual(b["kind"], "published development evidence")
        self.assertGreater(len(b["rows"]), 20)
        self.assertEqual(c.put("/api/research/documents").status_code, 405)
        self.assertEqual(c.delete("/api/research/document").status_code, 405)

    # ---------------------------------------------------------------- calibration before the analysis
    def test_11_calibration_before_analysis(self):
        c = self.client
        v = c.post("/api/demo/synthetic", json={"frames": 120}).json()
        url, payload = f"/api/videos/{v['id']}/calibration", v["demo_calibration"]["0"]
        self.assertFalse(c.get(f"/api/videos/{v['id']}").json()["calibrated"])
        before = c.get(url).json()
        self.assertTrue(before["before_analysis"])
        self.assertEqual((len(before["segments"]), before["segments"][0]["saved_payload"]), (1, None))

        two_frames = dict(payload, frame_index=None, frame_indices=[0] * (len(payload["image_points"]) - 1) + [5])
        self.assertEqual(c.post(f"{url}/preview", json=two_frames).json()["code"], "several_frames")
        self.assertEqual(c.put(url, json=dict(payload, frame_index=9999)).status_code, 422)
        shown = c.post(f"{url}/preview", json=dict(payload, view_frame=0)).json()
        self.assertTrue(shown["ok"] and shown["view"]["usable"] and shown["view"]["markings"])
        elsewhere = c.post(f"{url}/preview", json=dict(payload, view_frame=20)).json()   # the camera is not registered yet
        self.assertEqual((elsewhere["ok"], elsewhere["view"]["usable"], elsewhere["view"]["markings"]), (True, False, []))

        self.assertTrue(c.put(url, json=payload).json()["saved"])
        self.assertTrue(c.get(f"/api/videos/{v['id']}").json()["calibrated"])
        job = c.post("/api/jobs", json=dict(video_id=v["id"], detector="scripted_synthetic", annotate=True)).json()
        done = wait(c, job["id"])
        self.assertEqual(done["status"], "succeeded", done.get("error"))
        # measured and drawn in the one pass: nothing to reanalyse or redraw
        self.assertTrue(done["freshness"]["annotated"]["fresh"] and done["freshness"]["report_matches_calibration"])
        rep = c.get(f"/api/jobs/{job['id']}/report").json()["report"]
        self.assertEqual(rep["calibration"]["mode"], "calibrated")
        self.assertGreaterEqual(sum(p["status"] == "measured" for p in rep["players"].values()), 6)
        shot = c.get(f"/api/jobs/{job['id']}/calibration").json()["segments"][0]
        self.assertEqual(shot["saved_payload"]["image_points"], payload["image_points"])   # stays editable as the shot's calibration
        self.assertTrue(shot["diagnostics"]["ok"])

        self.assertTrue(c.delete(url).json()["removed"])
        plain = wait(c, c.post("/api/jobs", json=dict(video_id=v["id"], detector="scripted_synthetic", annotate=False)).json()["id"])
        self.assertEqual(c.get(f"/api/jobs/{plain['id']}/report").json()["report"]["calibration"]["mode"], "uncalibrated")

    def test_99_research_records_unchanged(self):
        self.assertEqual(tree_hash("results", "docs", "experiments", "README.md", "ROADMAP.md"), self.research_before)


if __name__ == "__main__":
    unittest.main()
