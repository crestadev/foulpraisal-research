import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.replay_motion_tracking import INPUTS, inclusive_iou, run_sequence


class MotionControlTests(unittest.TestCase):
    def test_pixel_inclusive_iou_and_empty_detections(self):
        left = np.array([[0, 0, 1, 1], [0, 0, 0, 0]], dtype=float)
        right = np.array([[1, 1, 2, 2], [0, 0, 0, 0], [3, 3, 4, 4]], dtype=float)
        np.testing.assert_allclose(inclusive_iou(left, right), [[1/7, 1/4, 0], [0, 1, 0]])
        self.assertEqual(inclusive_iou(left[:0], right).shape, (0, 3))

    def test_declared_frames_are_visited_and_ids_never_reach_association(self):
        inputs = []

        class Tracker:
            def __init__(self, args, frame_rate):
                pass

            def update(self, dets, input_size, output_size):
                inputs.append(dets.tolist())
                return []

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "det").mkdir()
            (folder / "seqinfo.ini").write_text("[Sequence]\nseqLength=3\nimHeight=100\nimWidth=120\nframeRate=25")
            (folder / "det/det.txt").write_text("2,987,10,12,0,8,1,-1,-1,-1\n")
            out = folder / "predictions.txt"
            row = run_sequence(Tracker, folder, out)
            self.assertEqual(inputs, [[], [[10., 12., 10., 20., 1.]], []])
            self.assertEqual((row["frames"], row["detections"], row["zero_width"]), (3, 1, 1))
            with self.assertRaises(FileExistsError):
                run_sequence(Tracker, folder, out)

    def test_published_control_covers_every_sequence_and_balances_counts(self):
        out = Path(__file__).resolve().parents[1] / "results/motion-control-002"
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(hashlib.sha256(INPUTS.read_bytes()).hexdigest(), summary["sequence_manifest_sha256"])
        with INPUTS.open(newline="") as stream:
            expected = {r["sequence"]: int(r["gt_boxes"]) for r in csv.DictReader(stream)}
        with (out / "per-sequence.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({r["sequence"] for r in rows}, set(expected))
        for row in rows:
            self.assertEqual(int(row["CLR_TP"]) + int(row["CLR_FN"]), expected[row["sequence"]])
        for key in ("frames", "detections", "predictions"):
            self.assertEqual(sum(int(r[key]) for r in rows), summary[key])
        for key in ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Frag", "MT", "PT", "ML"):
            self.assertEqual(sum(int(r[key]) for r in rows), summary["combined"][key])
        self.assertEqual(summary["combined"]["CLR_TP"] + summary["combined"]["CLR_FP"], summary["predictions"])
