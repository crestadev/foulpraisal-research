"""Geometry checks with known line locations and artificial occlusions."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import calibration as cal, camera, geometry, run


class PitchAlignment(unittest.TestCase):
    def setUp(self):
        self.image = np.full((220, 300, 3), (44, 116, 58), np.uint8)
        self.lines = [np.column_stack([np.arange(160), np.full(160, 80)]),
                      np.column_stack([np.full(160, 80), np.arange(160)])]
        self.true = np.array([142, 106])
        self.initial = np.array([[1., 0, 65], [0, 1., 22], [0, 0, 1.]])

    def refine(self, click=(145, 102)):
        return geometry.refine_intersection(self.image, self.initial, np.array([80, 80]), click, self.lines)

    def test_corrects_two_crossing_stripes_with_a_partial_obstruction(self):
        cv2.line(self.image, (10, 106), (285, 106), (245, 245, 245), 3)
        cv2.line(self.image, (142, 10), (142, 202), (245, 245, 245), 3)
        self.image[100:120, 158:189] = 40
        np.testing.assert_allclose(self.refine(), self.true, atol=.5)
        self.assertIsNone(self.refine(click=(115, 124)))

    def test_blank_parallel_and_unrelated_edges_do_not_move_clicks(self):
        self.assertIsNone(self.refine())
        cv2.line(self.image, (10, 106), (285, 106), (245, 245, 245), 3)
        self.assertIsNone(self.refine())
        self.lines[1] = self.lines[0].copy()
        self.assertIsNone(self.refine())
        self.image[:] = 225
        self.assertIsNone(self.refine())

    def test_only_plans_usable_marked_frames_of_the_same_shot(self):
        motion = camera.CameraMotion.static(10)
        pitch = np.array([[0, 0], [105, 0], [105, 68], [0, 68], [52.5, 34], [16.5, 13.84]])
        image = 8*pitch + 30
        fit = cal.fit_calibration(image, pitch)
        payload = dict(image_points=image.tolist(), pitch_points=pitch.tolist(), frame_indices=[1, 2, 1, 3, 4, 5])
        motion.state[2] = camera.LOST_TRACKING
        motion.segment[4:] = 1
        plan = geometry.alignment_plan({"0": payload}, motion, {0: fit}, run.point_frames)
        self.assertEqual(sorted(plan), [1, 3])
        self.assertEqual([p[1] for p in plan[1]], [0, 2])
        self.assertFalse(geometry._accept_fit(fit, fit))
        self.assertFalse(geometry._accept_fit(fit, None))
