import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.api.app import AnalysisRequest
from service.pipeline import stages


class ModelSafeguards(unittest.TestCase):
    def test_unverified_checkpoints_are_refused_before_model_loading(self):
        with tempfile.TemporaryDirectory() as d, patch.object(stages, "original_modules_on_path", return_value=Path(d)):
            for factory, name in [(stages.YoloDetector, "yolo_detection/best.pt"),
                                  (stages.ReidEmbedder, "reid/osnet_x0_25_soccernet.pth")]:
                path = Path(d) / "using_models" / name
                path.parent.mkdir(parents=True)
                path.write_bytes(b"unrecognized")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    factory()

    def test_detection_controls_cannot_request_discarded_detections(self):
        for key in ("player_conf", "referee_conf", "ball_conf"):
            with self.assertRaises(ValueError):
                AnalysisRequest(video_id="video", **{key: 0.09})
            self.assertEqual(getattr(AnalysisRequest(video_id="video", **{key: 0.10}), key), stages.DETECTOR_FLOOR)


if __name__ == "__main__":
    unittest.main()
