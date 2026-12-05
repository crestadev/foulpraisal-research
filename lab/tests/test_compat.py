import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat"))
from cython_bbox import bbox_overlaps


def reference(boxes, queries):
    out = np.zeros((len(boxes), len(queries)))
    for k, q in enumerate(queries):
        area_q = (q[2] - q[0] + 1) * (q[3] - q[1] + 1)
        for n, b in enumerate(boxes):
            iw = min(b[2], q[2]) - max(b[0], q[0]) + 1
            if iw > 0:
                ih = min(b[3], q[3]) - max(b[1], q[1]) + 1
                if ih > 0:
                    ua = (b[2] - b[0] + 1) * (b[3] - b[1] + 1) + area_q - iw * ih
                    out[n, k] = iw * ih / ua
    return out


class BboxShim(unittest.TestCase):
    def test_matches_the_loop_definition_including_empty_and_disjoint_inputs(self):
        rng = np.random.default_rng(3)
        xy = rng.uniform(0, 200, (12, 2))
        boxes = np.hstack([xy, xy + rng.uniform(5, 80, (12, 2))])
        xy = rng.uniform(0, 200, (9, 2))
        queries = np.hstack([xy, xy + rng.uniform(5, 80, (9, 2))])
        np.testing.assert_allclose(bbox_overlaps(boxes, queries), reference(boxes, queries))
        self.assertEqual(bbox_overlaps(boxes[:0], queries).shape, (0, 9))
        self.assertEqual(bbox_overlaps(np.array([[0, 0, 9, 9]]), np.array([[50, 50, 60, 60]]))[0, 0], 0.0)
        self.assertAlmostEqual(bbox_overlaps(np.array([[0, 0, 9, 9]]), np.array([[0, 0, 9, 9]]))[0, 0], 1.0)

    def test_edge_cases_follow_the_pixel_inclusive_convention(self):
        cases = {
            "touching edge shares one pixel column": ([[0, 0, 9, 9]], [[9, 0, 18, 9]], 10 / (100 + 100 - 10)),
            "adjacent without shared pixel": ([[0, 0, 9, 9]], [[10, 0, 19, 9]], 0.0),
            "degenerate point box counts as one pixel": ([[5, 5, 5, 5]], [[5, 5, 5, 5]], 1.0),
            "point inside a box": ([[0, 0, 9, 9]], [[5, 5, 5, 5]], 1 / 100),
            "negative coordinates": ([[-10, -10, -1, -1]], [[-5, -5, 4, 4]], 25 / (100 + 100 - 25)),
            "contained box": ([[0, 0, 19, 19]], [[5, 5, 14, 14]], 100 / 400),
            "inverted box has no overlap": ([[10, 10, 0, 0]], [[0, 0, 9, 9]], None),
        }
        for name, (a, b, expected) in cases.items():
            got = bbox_overlaps(np.array(a), np.array(b))
            ref = reference(np.array(a, dtype=float), np.array(b, dtype=float))
            np.testing.assert_allclose(got, ref, err_msg=name)
            if expected is not None:
                self.assertAlmostEqual(got[0, 0], expected, msg=name)

    def test_dtype_layout_and_large_batches_match_the_reference(self):
        rng = np.random.default_rng(11)
        xy = rng.uniform(0, 1900, (150, 2))
        boxes = np.hstack([xy, xy + rng.uniform(1, 300, (150, 2))])
        xy = rng.uniform(0, 1900, (130, 2))
        queries = np.hstack([xy, xy + rng.uniform(1, 300, (130, 2))])
        expected = reference(boxes, queries)
        for dtype in (np.float32, np.float64, np.int32):
            got = bbox_overlaps(boxes.astype(dtype), queries.astype(dtype))
            ref = reference(boxes.astype(dtype).astype(float), queries.astype(dtype).astype(float))
            np.testing.assert_allclose(got, ref)
        np.testing.assert_allclose(bbox_overlaps(boxes[::2], queries[::3]), expected[::2, ::3])
        np.testing.assert_allclose(bbox_overlaps(np.asfortranarray(boxes), queries), expected)
        self.assertEqual(bbox_overlaps(boxes, queries).dtype, np.float64)
        self.assertTrue(np.all((expected >= 0) & (expected <= 1)))
        self.assertEqual(bbox_overlaps(np.empty((0, 4)), np.empty((0, 4))).shape, (0, 0))


if __name__ == "__main__":
    unittest.main()
