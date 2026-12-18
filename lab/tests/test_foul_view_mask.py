"""Exercise the optional original scorer without opening video files or checkpoints."""
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ORIGINAL = os.environ.get("FOULPRAISAL_ORIGINAL_AI")
SCORER = Path(ORIGINAL or ".") / "foul" / "scripts" / "batch_scorer.py"


@unittest.skipUnless(ORIGINAL and SCORER.is_file(), "The original batch scorer is not installed")
class BatchViewMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        spec = importlib.util.spec_from_file_location("original_batch_scorer", SCORER)
        cls.scorer = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(cls.scorer)

    def score(self, paths):
        torch = self.torch
        cfg = SimpleNamespace(dataset=SimpleNamespace(num_views=4, clip_len=16, image_size=224),
                              model=SimpleNamespace(backbone_feature_dim=512))
        calls = []

        def decode(name, *args):
            if name == "bad.mp4":
                raise ValueError("decode failed")
            return torch.ones(2)

        def head(features, view_mask):
            calls.append((features, view_mask))
            return torch.zeros(1)

        with patch.object(self.scorer, "_load_clip", decode):
            result = self.scorer.score_incident(lambda clip: torch.ones(1, 512), [head] * 4, cfg, paths, torch.device("cpu"), 0.5)
        return result, calls

    def test_only_decoded_features_are_enabled_for_every_head(self):
        for total in (2, 3, 4):
            for failed in (False, True):
                with self.subTest(views=total, failed=failed):
                    paths = ["ok.mp4"] * total
                    if failed:
                        paths[1] = "bad.mp4"
                    used = total - int(failed)
                    result, calls = self.score(paths)
                    self.assertEqual(result["num_views_used"], used)
                    self.assertEqual(result["status"], "partial" if failed else "ok")
                    if failed:
                        self.assertIn("bad.mp4", result["error"])
                    self.assertEqual(len(calls), 4)
                    for features, mask in calls:
                        self.assertEqual(mask.tolist(), [[True] * used + [False] * (4 - used)])
                        self.assertEqual(features.dtype, self.torch.float32)
                        self.assertEqual(features.any(dim=-1).tolist(), mask.tolist())

    def test_no_valid_video_is_a_failure_without_a_decision(self):
        result, calls = self.score(["bad.mp4", "bad.mp4"])
        self.assertEqual(calls, [])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["num_views_used"], 0)
        self.assertIsNone(result["label"])
        self.assertIsNone(result["prob_foul"])


if __name__ == "__main__":
    unittest.main()
