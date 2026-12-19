"""Regression tests for inference only. All frames, features and logits here are synthetic."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import foul


def constant(logit):
    return lambda batch, mask: torch.tensor([[float(logit)]])


class FoulScoring(unittest.TestCase):
    def test_float32_mask_and_reference_decision_at_equality(self):
        for n in (1, 2, 3, 4):
            calls = []

            def head(batch, mask):
                calls.append(1)
                self.assertEqual(batch.dtype, torch.float32)
                self.assertEqual(mask.tolist(), [[True] * n + [False] * (4 - n)])
                self.assertEqual(batch.any(dim=-1).tolist(), mask.tolist())
                return torch.zeros(1, 1)

            result = foul.score([torch.ones(512, dtype=torch.float16)] * n, [head] * 4)
            self.assertEqual(len(calls), 4)
            self.assertEqual(result["label"], "foul")
            self.assertEqual(result["foul_score"], 0.5)
            self.assertEqual([h["seed"] for h in result["heads"]], [42, 123, 3407, 7])

    def test_average_scores_before_decision_even_when_most_heads_disagree(self):
        heads = [constant(0.1)] * 3 + [constant(-6)]
        result = foul.score([torch.ones(512)], heads)
        self.assertEqual(result["foul_votes"], 3)
        self.assertEqual(result["label"], "no_foul")
        self.assertAlmostEqual(result["foul_score"], torch.tensor([.1, .1, .1, -6.]).sigmoid().mean().item())

    def test_refuse_invalid_features_incomplete_ensemble_or_nonfinite_outputs(self):
        feature, heads = torch.zeros(512), [constant(0)] * 4
        for features in ([], [feature] * 5, [feature.long()], [feature[:10]], [feature + float("nan")]):
            with self.assertRaises(ValueError):
                foul.score(features, heads)
        for invalid in (heads[:3], heads[:3] + [constant(float("inf"))]):
            with self.assertRaises(ValueError):
                foul.score([feature], invalid)

    def test_inclusive_sampling_rgb_and_normalisation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "window.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
            for i in range(41):
                frame = np.full((48, 64, 3), [20, 100, i * 5], dtype=np.uint8)
                writer.write(frame)
            writer.release()
            indices = foul.sample_indices(5, 39)
            self.assertEqual(indices, [5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34, 37, 39])
            rgb = foul.sample(path, indices, lambda: None)
            self.assertEqual(rgb.shape, (16, 224, 224, 3))
            np.testing.assert_allclose(rgb[:, 0, 0, 0], np.array(indices) * 5, atol=4)
            batch = foul.clip_tensor(rgb)
            self.assertEqual(batch.shape, (1, 3, 16, 224, 224))
            self.assertEqual(batch.dtype, torch.float32)
            self.assertAlmostEqual(batch[0, 0, 0, 0, 0].item(), (rgb[0, 0, 0, 0] / 255 - .485) / .229, places=5)
            with self.assertRaisesRegex(ValueError, "frame"):
                foul.sample(path, foul.sample_indices(5, 42), lambda: None)
        for bounds in [(-1, 15), (2, 16), (0, 900), (9, 1)]:
            with self.assertRaises(ValueError):
                foul.sample_indices(*bounds)

    def test_missing_or_mismatched_assets_fail_without_downloading(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"FOULPRAISAL_ORIGINAL_AI": ""}), \
                patch.object(torch.hub, "get_dir", return_value=temp):
            self.assertFalse(foul.availability()["available"])
            p = Path(temp) / "checkpoints" / foul.BACKBONE
            p.parent.mkdir()
            p.write_bytes(b"unverified")
            self.assertIn("failed verification", " ".join(foul.availability()["issues"]))
            with self.assertRaises(ValueError):
                foul.V7c(Path(temp), p)

    @unittest.skipUnless(os.environ.get("FOULPRAISAL_ORIGINAL_AI"), "Original V7c heads unavailable")
    @torch.inference_mode()
    def test_real_heads_match_replay_on_generated_features(self):
        replay = foul.reference()
        heads, _ = replay.load_heads(Path(os.environ["FOULPRAISAL_ORIGINAL_AI"]), foul.inventory())
        features = [torch.linspace(-i, 1, 512) for i in range(1, 5)]
        for n in (1, 2, 3, 4):
            _, scores = replay.score_views(features[:n], heads)
            self.assertEqual([r["score"] for r in foul.score(features[:n], heads)["heads"]], scores)


if __name__ == "__main__":
    unittest.main()
