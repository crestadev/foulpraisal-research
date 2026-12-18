import sys
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import export


class Overlay(unittest.TestCase):
    def test_dense_and_edge_labels_stay_separate_and_above_controls(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        boxes = [(-5, 0, 15, 65), (614, 300, 642, 362)] + [(300 + i, 220, 320 + i, 290) for i in range(8)]
        labels = [(box, (255, 255, 255), export._label_lines(f"#{i} ~8", (18, 12))) for i, box in enumerate(boxes)]
        rects = export._draw_labels(frame, labels, boxes, ["camera", "jersey"])
        self.assertEqual(len(rects), len(boxes))
        for x, y, right, bottom in rects:
            self.assertTrue(0 <= x < right <= 640 and 38 <= y < bottom <= 360 * 0.78)
        self.assertFalse(any(export._intersects(a, b) for a, b in combinations(rects, 2)))

    def test_zero_is_measured_and_missing_never_inherits_distance(self):
        self.assertEqual(export._label_lines("#1", (0, 0)), ["#1  0.0 m", "0.0 km/h"])
        self.assertEqual(export._label_lines("#1", (None, None)), ["#1  N/A m", "N/A km/h"])
        self.assertEqual(export._label_lines("", None), [])

    def test_tiny_frame_does_not_clip_or_overwrite_a_label(self):
        self.assertIsNone(export._label_rect((0, 0, 5, 5), (25, 12), (0, 0, 12, 12), [], []))


if __name__ == "__main__":
    unittest.main()
