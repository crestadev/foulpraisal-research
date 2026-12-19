import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from service.api.app import create_app
from service.api.store import Settings
from service.pipeline import stages
from test_api import wait


class StandaloneDemo(unittest.TestCase):
    def test_generated_clip_reaches_playback_and_exports_without_original_application(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"FOULPRAISAL_ORIGINAL_AI": ""}), \
                patch.object(stages, "ByteTrackAssociator", side_effect=AssertionError("private tracker loaded")), \
                patch.object(stages, "ReidEmbedder", side_effect=AssertionError("private appearance model loaded")), \
                TestClient(create_app(Settings(Path(d), 1, "127.0.0.1", 8765))) as client:
            self.assertFalse(client.get("/api/models").json()["original_configured"])
            video = client.post("/api/demo/synthetic", json={"frames": 90}).json()
            vid = video["id"]
            cal = client.get(f"/api/videos/{vid}/calibration").json()["demo_payloads"]["0"]
            self.assertTrue(client.put(f"/api/videos/{vid}/calibration", json=cal).is_success)
            job = client.post("/api/jobs", json=dict(video_id=vid, detector="scripted_synthetic", layers=["ids", "pitch"])).json()
            jid = job["id"]
            done = wait(client, jid)
            self.assertEqual(done["status"], "succeeded", done["error"])
            bundle = client.get(f"/api/jobs/{jid}/report").json()
            self.assertEqual(bundle["provenance"]["tracker"], "scripted_synthetic")
            self.assertIsNone(bundle["provenance"]["appearance"])
            self.assertEqual(bundle["report"]["jersey"]["status"], "not_run")
            self.assertEqual(sum(p["status"] == "measured" for p in bundle["report"]["player_table"]), 8)
            self.assertEqual(bundle["freshness"]["annotated"]["layers"], ["ids", "pitch"])
            rev = bundle["freshness"]["report_revision"]
            url = f"/api/jobs/{jid}/review"
            self.assertEqual(client.get(url, params={"revision": "old"}).status_code, 409)
            self.assertEqual(client.get(url, params={"limit": 601}).status_code, 422)
            window = client.get(url, params={"revision": rev, "start": 44, "limit": 2}).json()
            self.assertEqual(len(window["frames"]), 2)
            records = client.get(f"/api/jobs/{jid}/artifacts/movement_observations.csv").text.splitlines()
            expected = {r["track_id"]: r for r in csv.DictReader(records) if r["frame"] == "44"}
            self.assertEqual(len(window["frames"][0]), 8)
            for player in window["frames"][0]:
                row = expected[player["id"]]
                self.assertEqual(player["distance"], float(row["cumulative_distance_m"]))
                self.assertEqual(player["speed"], float(row["speed_kmh"]))
            self.assertEqual(client.get(url).json()["frames"][0][0]["reason"], "speed_window")
            self.assertEqual(client.get(url, params={"start": 90}).json()["frames"], [])
            self.assertEqual(client.get(f"/api/videos/{vid}/file").status_code, 200)
            changes = f"/api/jobs/{jid}/corrections"
            edit = dict(track_id=1, start=0, end=40, identity="P9", team=2, reason="Review", version=0)
            self.assertEqual(client.post(changes, json=dict(edit, end=999)).status_code, 422)
            log = client.post(changes, json=edit).json()
            self.assertEqual(len(log["active"]), 1)
            self.assertEqual(client.post(changes, json=edit).status_code, 409)
            self.assertEqual(client.post(changes, json=dict(edit, version=1, track_id=2)).status_code, 409)
            other = dict(edit, version=1, start=41, end=89, identity="P10")
            self.assertEqual(len(client.post(changes, json=other).json()["active"]), 2)
            undo = client.post(f"{changes}/{log['active'][0]['id']}/undo").json()
            self.assertEqual(len(undo["events"]), 3)
            self.assertEqual(len(undo["active"]), 1)
            self.assertEqual(client.get(f"/api/jobs/{jid}/report").json(), bundle)
            url = f"/api/jobs/{jid}/calibration/0"
            mixed = dict(cal, frame_index=None, frame_indices=[0, 0, 0, 10, 10, 10])
            mixed["image_points"] = [[x - shift, y] for (x, y), shift in zip(cal["image_points"], mixed["frame_indices"])]
            preview = client.post(url + "/preview", json=dict(mixed, view_frame=15)).json()
            self.assertTrue(preview["ok"])
            self.assertGreaterEqual(len(preview["view"]["trusted_region"]), 4)
            self.assertEqual([p["frame"] for p in preview["per_point"]], mixed["frame_indices"])
            self.assertEqual(client.put(url, json=mixed).status_code, 200)
            self.assertEqual(client.get(f"/api/jobs/{jid}/review").status_code, 409)
            self.assertFalse(client.post(f"/api/jobs/{jid}/reanalyse").json()["models_run"])
            self.assertEqual(client.get(changes).json(), undo)
            for name in ("players.csv", "tracks.csv"):
                self.assertEqual(client.get(f"/api/jobs/{jid}/artifacts/{name}").status_code, 200)
            self.assertEqual(client.get(f"/api/jobs/{jid}/artifacts/annotated.mp4").status_code, 409)


if __name__ == "__main__":
    unittest.main()
