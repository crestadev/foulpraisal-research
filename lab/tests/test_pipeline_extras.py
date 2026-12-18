import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline import Scene, execute, read_csv, strict_json  # noqa: E402
from service import headless  # noqa: E402
from service.pipeline import run, stages  # noqa: E402


class FullTrackletAndCli(unittest.TestCase):
    def test_full_tracklet_jersey_reading_streams_every_frame(self):
        with tempfile.TemporaryDirectory() as d:
            scene = Scene(d, frames=30, seed=7)
            out = Path(d) / "full"
            execute(scene, out, None, jersey=True, config=run.PipelineConfig(annotate=False, jersey_arms=(), jersey_full=True))
            j = strict_json(out / "raw" / "jersey.json")
            self.assertTrue(j["tracks"])
            self.assertEqual(j["crops_scored"], sum(t["frames"] for t in j["tracks"].values()))
            report = strict_json(out / "report.json")
            self.assertEqual(report["jersey"]["advisory_budget"], "full")
            self.assertTrue(all(p["jersey_advisory"]["frame_budget"] == "full" for p in report["players"].values()))
            for t in j["tracks"].values():
                self.assertEqual(set(t["arms"]), {"full"})
                full = t["arms"]["full"]
                self.assertEqual(full["mode"], "offline_full")
                self.assertEqual(full["frames_used"], t["frames"])
                self.assertEqual(full["aggregation"], "mean_probability_streaming")
                self.assertIn(full["status"], {"number", "abstain", "unreadable"})

    def test_cli_reanalyse_applies_a_new_calibration_without_models(self):
        with tempfile.TemporaryDirectory() as d:
            scene = Scene(d, frames=90, seed=8)
            out = Path(d) / "run"
            execute(scene, out, None, jersey=False, embedder=stages.ScriptedEmbedder())
            self.assertEqual(strict_json(out / "report.json")["calibration"]["mode"], "uncalibrated")
            file = Path(d) / "calibration.json"
            file.write_text(json.dumps({"segments": {"0": scene.payload()}}))
            self.assertEqual(headless.main(["--reanalyse", str(out), "--calibration", str(file), "--no-annotate"]), 0)
            report = strict_json(out / "report.json")
            self.assertEqual(report["calibration"]["mode"], "calibrated")
            self.assertTrue(any(p["observed_distance_m"] is not None for p in report["players"].values()))
            self.assertTrue(any(r["projection_status"] == "trusted" for r in read_csv(out / "tracks.csv")))


if __name__ == "__main__":
    unittest.main()
