"""Known paint offsets, camera interruptions and the inverse used for foot positions."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import calibration as cal, camera, pan, touchline as edge


class TouchlineTest(unittest.TestCase):
    def setUp(self):
        self.pitch = cal.PitchSpec()
        self.h = np.array([[10., 0., 50.], [0., 7., 60.], [0., 0., 1.]])
        self.section = edge.section(self.h, self.pitch, 1150)
        self.params = np.r_[self.section, 2.5, -.5, -1.5]
        self.mapping = edge.EdgeMapping(np.array([self.params, np.full(9, np.nan)]))

    def test_both_orientations_and_unsupported_perspectives(self):
        np.testing.assert_allclose(self.section, [50, 1100, 60, 60, 84, 84])
        reversed_view = self.h @ np.array([[-1, 0, 105], [0, -1, 68], [0, 0, 1]])
        np.testing.assert_allclose(edge.section(reversed_view, self.pitch, 1150), self.section)
        self.assertIsNone(edge.section(np.eye(3), self.pitch, 1150))
        self.assertIsNone(edge.section(self.h @ np.diag([1, .1, 1]), self.pitch, 1150))
        self.assertIsNone(edge.section(self.h @ np.array([[1, 0, 0], [0, 1, 0], [-.02, 0, 1]]), self.pitch, 1150))

    def test_visible_paint_under_partial_occlusion(self):
        image = np.full((600, 1150, 3), (40, 128, 66), np.uint8)
        x = np.arange(50., 1101.)
        src = np.column_stack([x, np.full(len(x), 60.)])
        truth = self.mapping.to_image(0, src)
        cv2.polylines(image, [np.rint(truth*16).astype(np.int32)], False, (228, 242, 228), 1, cv2.LINE_AA, 4)
        image[34:45] = 230
        image[39:98, 330:445] = 12
        obs = edge._observations(image, self.section, [[330, 39, 445, 98]])
        coef, test = edge._estimate(obs)
        predicted = np.polynomial.polynomial.polyval((x-575)/525, coef)
        self.assertLess(np.mean(abs(predicted-(truth[:, 1]-60))), .25)
        self.assertLess(edge._score(test, coef)["after_px"], .35)
        self.assertIsNone(edge._observations(image, self.section, [[0, 0, 1150, 600]]))
        image[:] = [40, 128, 66]
        self.assertIsNone(edge._estimate(edge._observations(image, self.section, [])))

    def test_bad_checks_and_partial_coverage_cannot_move_the_line(self):
        samples = np.column_stack([np.arange(30), np.linspace(-1., 1., 30), np.full(30, 2.)])
        self.assertIsNone(edge._estimate(samples[:14]))
        samples[1::3, 2] = -2
        self.assertIsNone(edge._estimate(samples))
        samples[:, 2] = 6
        self.assertIsNone(edge._estimate(samples))

    def test_projection_round_trip_and_unchanged_midfield(self):
        motion = camera.CameraMotion.static(2)
        motion.touchline = self.mapping
        pts = np.array([[575., 60.], [290., 86.], [660., 144.], [1100., 403.]])
        display = motion.image_pixels(0, pts)
        self.assertAlmostEqual(display[0, 1], 62.5)
        self.assertGreater(display[1, 1], 86.)
        np.testing.assert_array_equal(display[2:], pts[2:])
        np.testing.assert_array_equal(display[:, 0], pts[:, 0])
        np.testing.assert_allclose(motion.map_to_reference([0]*4, display), pts, atol=1e-5)
        np.testing.assert_allclose(motion.to_reference(0, display[0]), pts[0], atol=1e-5)
        np.testing.assert_array_equal(motion.map_to_reference([1]*4, pts), pts)
        np.testing.assert_array_equal(motion.image_pixels(1, pts), pts)

    def test_no_supported_interval_means_no_interpolation(self):
        test = np.column_stack([np.arange(6), np.linspace(-1., 1., 6), np.full(6, 1.)])
        anchors = {i: (np.array([1., 0., 0.]), test) for i in (0, 6, 12, 18, 24)}
        bounds = {i: self.section for i in range(25)}
        times = np.arange(25) / 25
        params, _ = edge._smooth(anchors, bounds, times, (0, 24))
        self.assertEqual(len(params), 25)
        self.assertFalse(edge._smooth(dict(list(anchors.items())[:2]), bounds, times, (0, 24))[0])
        anchors[12] = (np.array([-4., 0., 0.]), test)
        params, _ = edge._smooth(anchors, bounds, times, (0, 24))
        self.assertNotIn("12", params)

    def test_changed_calibration_and_out_of_shot_correction(self):
        motion = camera.CameraMotion.static(2)
        evidence = dict(method=pan.METHOD, sampled_frames=1,
                        shots={"0": dict(base_h=np.eye(3).tolist(), pitch=[105, 68],
                                         warps={"0": np.eye(3).tolist()}, checks={})},
                        touchline=dict(method=edge.METHOD, sampled_frames=1,
                                       shots={"0": dict(params={"1": self.params.tolist()}, checks={})}))
        points = [[0, 0], [105, 0], [105, 68], [0, 68]]
        fit = cal.fit_calibration(points, points)
        with self.assertRaisesRegex(ValueError, "outside"):
            pan.for_pitch(motion, evidence, {0: fit})
        projected, summary = pan.for_pitch(motion, evidence, {})
        self.assertEqual(summary["touchline"]["corrected_frames"], 0)
        np.testing.assert_array_equal(projected.map_to_reference([1], [[575, 60]]), [[575, 60]])
