"""Exercise the replay's production scoring function without private weights."""

import unittest

import torch

from scripts.replay_validation import score_views


class ProbeHead(torch.nn.Module):
    def __init__(self, weight: float):
        super().__init__()
        self.project = torch.nn.Linear(512, 1, bias=False, dtype=torch.float32)
        self.project.weight.data.fill_(weight / 512)
        self.calls = []

    def forward(self, batch, mask):
        self.calls.append((batch.dtype, mask.tolist()))
        return self.project(batch)[mask].mean()


class ReplayDtypeTest(unittest.TestCase):
    @torch.inference_mode()
    def test_padded_and_fully_populated_half_precision_incidents(self):
        for views in (2, 3, 4):
            with self.subTest(views=views):
                heads = [ProbeHead(weight) for weight in (1, 2, 3, 4)]
                inputs = [torch.full((512,), i / 4, dtype=torch.float16)
                          for i in range(1, views + 1)]
                status, scores = score_views(inputs, heads)
                if views == 4:
                    self.assertRegex(status.lower(), r"dtype|scalar type")
                    self.assertEqual(heads[0].calls[0][0], torch.float16)
                else:
                    self.assertEqual(status, "ok")
                    self.assertEqual(heads[0].calls[0][0], torch.float32)
                for index, (head, score) in enumerate(zip(heads, scores), start=1):
                    self.assertEqual(head.calls[-1], (torch.float32, [[True]*views + [False]*(4-views)]))
                    expected = torch.tensor((views+1)/8 * index).sigmoid().item()
                    self.assertAlmostEqual(score, expected, places=6)
                self.assertEqual(len(scores), 4)
