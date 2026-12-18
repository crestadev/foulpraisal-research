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
            for name in ("annotated.mp4", "players.csv"):
                self.assertEqual(client.get(f"/api/jobs/{jid}/artifacts/{name}").status_code, 200)


if __name__ == "__main__":
    unittest.main()
