import itertools
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import calibration as cal

L, W = 105.0, 68.0
PITCH_CORNERS = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
PIXEL_CORNERS = np.float32([[420, 300], [1500, 300], [1850, 1000], [70, 1000]])
H_TRUE = cv2.getPerspectiveTransform(PITCH_CORNERS, PIXEL_CORNERS)


def to_pixels(points, H=H_TRUE):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2).astype(float)


def truth_points(n=300, seed=9):
    return np.random.default_rng(seed).uniform([2, 2], [L - 2, W - 2], (n, 2))


def errors(c, truth):
    p = c.project(to_pixels(truth))
    got = np.isfinite(p.x)
    return np.linalg.norm(np.c_[p.x, p.y][got] - truth[got], axis=1), p


CORNERS = [list(map(float, p)) for p in PITCH_CORNERS]
LANDMARKS = CORNERS + [[L / 2, W / 2], [11, W / 2], [L - 11, W / 2], [L / 2, 0], [L / 2, W], [16.5, 13.84]]


def fit_clean(pitch_points):
    return cal.fit_calibration(to_pixels(pitch_points), pitch_points)


class OriginalFailureCases(unittest.TestCase):
    def test_four_points_in_any_click_order_project_independent_points_exactly(self):
        truth = truth_points()
        rng = np.random.default_rng(1)
        for order in [rng.permutation(4) for _ in range(12)] + [[0, 1, 3, 2]]:
            c = fit_clean([CORNERS[i] for i in order])
            err, p = errors(c, truth)
            self.assertEqual(len(err), 300)
            self.assertLess(err.max(), 0.01)
            self.assertEqual(set(p.status), {cal.OK})

    def test_six_and_more_exact_points_are_accurate_not_tens_of_metres_off(self):
        err, _ = errors(fit_clean(LANDMARKS[:6]), truth_points())
        self.assertLess(err.max(), 0.01)
        err, _ = errors(fit_clean(LANDMARKS), truth_points())
        self.assertLess(err.max(), 0.01)

    def test_partial_pitch_calibration_flags_extrapolation_instead_of_rejecting_everything(self):
        half = [[0, 0], [52.5, 0], [0, W], [52.5, W]]
        c = fit_clean(half)
        truth = truth_points()
        err, p = errors(c, truth)
        status = np.array(p.status)
        self.assertTrue(np.all(status[truth[:, 0] < 45] == cal.OK))
        self.assertTrue(np.all(status[truth[:, 0] > 70] == cal.EXTRAPOLATED))
        self.assertTrue(np.all(np.isfinite(p.x[status == cal.EXTRAPOLATED])))
        self.assertLess(err[status == cal.OK].max(), 0.01)
        self.assertFalse(p.valid()[status == cal.EXTRAPOLATED].any())
        self.assertTrue(p.valid(allow_extrapolated=True).all())


class FittedResidualsAreNotAccuracy(unittest.TestCase):
    def test_four_noisy_points_fit_perfectly_yet_independent_error_is_large(self):
        rng = np.random.default_rng(4)
        noisy = to_pixels(CORNERS) + rng.normal(scale=3.0, size=(4, 2))
        c = cal.fit_calibration(noisy, CORNERS)
        report = cal.assess(c)
        self.assertLess(report["fitted_residuals"]["pitch_m"]["max"], 1e-4)
        independent, _ = errors(c, truth_points())
        self.assertGreater(independent.mean(), 0.1)
        self.assertEqual(report["consistency_grade"], "unassessed")
        self.assertIsNone(report["leave_one_out_m"])
        self.assertIn("zero by construction", " ".join(report["warnings"]))
        self.assertFalse(report["physical_accuracy_established"])
        self.assertIn("do not establish physical accuracy", report["statement"])
        self.assertNotIn("accuracy", {k for k in report if k != "physical_accuracy_established"})

    def test_overdetermined_fit_rejects_gross_outliers_and_reports_leave_one_out(self):
        rng = np.random.default_rng(6)
        pitch = np.array(LANDMARKS + [[30, 20], [75, 50]])
        pixels = to_pixels(pitch) + rng.normal(scale=1.5, size=(len(pitch), 2))
        pixels[[5, 9]] += [[45, -30], [-40, 35]]
        c = cal.fit_calibration(pixels, pitch)
        self.assertEqual(c.method, "ransac")
        self.assertFalse(c.inliers[[5, 9]].any())
        self.assertEqual(int(c.inliers.sum()), len(pitch) - 2)
        independent, _ = errors(c, truth_points())
        self.assertLess(np.median(independent), 1.5)
        report = cal.assess(c)
        self.assertEqual(len(report["leave_one_out_m"]["per_point_m"]), len(pitch))
        self.assertGreater(report["leave_one_out_m"]["max"], 3.0)
        self.assertIn("excluded", " ".join(report["warnings"]))
        self.assertIn(report["consistency_grade"], {"consistent", "marginal", "inconsistent"})

    def test_assessment_and_projection_use_the_same_homography(self):
        pitch = LANDMARKS
        c = fit_clean(pitch)
        p = c.project(c.image_points)
        report = cal.assess(c)
        direct = np.linalg.norm(np.c_[p.x, p.y] - c.pitch_points, axis=1)
        self.assertAlmostEqual(report["fitted_residuals"]["pitch_m"]["max"], float(direct.max()), places=9)
        self.assertEqual(c.to_dict()["homography_image_to_pitch"], c.H.tolist())

    def test_independent_validation_refuses_points_used_in_the_fit(self):
        c = fit_clean(LANDMARKS)
        with self.assertRaises(cal.CalibrationError) as ctx:
            cal.validate_independent(c, c.image_points[:3], c.pitch_points[:3])
        self.assertEqual(ctx.exception.code, "not_independent")
        truth = truth_points(40, seed=3)
        report = cal.validate_independent(c, to_pixels(truth), truth)
        self.assertEqual(report["kind"], "independent_holdout")
        self.assertLess(report["error_m"]["max"], 0.01)


class DegenerateAndInvalidInput(unittest.TestCase):
    def code(self, image, pitch, **kw):
        with self.assertRaises(cal.CalibrationError) as ctx:
            cal.fit_calibration(image, pitch, **kw)
        return ctx.exception.code

    def test_degenerate_geometry_is_detected(self):
        line = [[0, 10], [30, 10], [60, 10], [90, 10]]
        self.assertEqual(self.code(to_pixels([[0, 10], [30, 10], [60, 10], [90, 10]]), line), "collinear_image_points")
        three = [[0, 0], [50, 0], [100, 0], [50, 60]]
        self.assertEqual(self.code(to_pixels(three), three), "collinear_image_points")
        img = to_pixels(CORNERS)
        img[1] = img[0] + 0.3
        self.assertEqual(self.code(img, CORNERS), "duplicate_image_points")
        pit = [list(p) for p in CORNERS]
        pit[1] = [0.01, 0.01]
        self.assertEqual(self.code(to_pixels(CORNERS), pit), "duplicate_pitch_points")
        self.assertEqual(self.code(to_pixels(CORNERS[:3]), CORNERS[:3]), "too_few_points")
        self.assertEqual(self.code(to_pixels(CORNERS), CORNERS[:3]), "length_mismatch")
        bad = to_pixels(CORNERS)
        bad[2] = np.nan
        self.assertEqual(self.code(bad, CORNERS), "non_finite")
        self.assertEqual(self.code([1, 2, 3], CORNERS), "bad_shape")

    def test_swapped_pairs_are_reported_as_inconsistent_pairing(self):
        swapped = [CORNERS[1], CORNERS[0], CORNERS[2], CORNERS[3]]
        self.assertIn(self.code(to_pixels(CORNERS), swapped), {"pairing_inconsistent", "points_across_horizon"})

    def test_points_on_both_sides_of_the_horizon_are_rejected(self):
        G = np.array([[1, 0, 0], [0, 1, 0], [0, 0.01, -1]], float)
        img = np.array([[100, 50], [300, 50], [100, 200], [300, 200], [200, 100]], float)
        pit = cv2.perspectiveTransform(img.reshape(-1, 1, 2), G).reshape(-1, 2)
        self.assertIn(self.code(img, pit), {"points_across_horizon", "pairing_inconsistent"})

    def test_ill_conditioned_views_are_rejected(self):
        img = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], float)
        pit = np.array([[0, 0], [100, 0], [100, 5], [0, 5]], float)
        strict = cal.Thresholds(sensitivity_fail_m_per_px=0.01)
        self.assertEqual(self.code(img, pit, thresholds=strict), "ill_conditioned")

    def test_projection_status_covers_horizon_pitch_bounds_and_non_finite(self):
        c = fit_clean(CORNERS)
        v = next(v for v in np.linspace(300, -5000, 400) if np.sign(cal._apply(c.H, np.array([[900.0, v]]))[1][0]) != c.w_sign)
        pixels = np.array([[900.0, v], [900.0, 650.0], [40.0, 1070.0], [np.nan, 5.0]])
        p = c.project(pixels)
        self.assertEqual(p.status[0], cal.BEHIND_HORIZON)
        self.assertEqual(p.status[1], cal.OK)
        self.assertEqual(p.status[3], cal.NON_FINITE)
        self.assertTrue(np.isnan(p.x[0]) and np.isnan(p.y[0]) and np.isnan(p.x[3]))
        self.assertEqual(c.transform_point_validated([900.0, v])[1], cal.BEHIND_HORIZON)

    def test_pitch_dimensions_are_configurable(self):
        pitch = [[0, 0], [100, 0], [100, 64], [0, 64]]
        c = cal.fit_calibration(to_pixels(pitch), pitch, cal.PitchSpec(length=100, width=64))
        inside = c.project(cal._apply(c.H_inv, np.array([[101.5, 30.0]]))[0])
        beyond = c.project(cal._apply(c.H_inv, np.array([[103.5, 30.0]]))[0])
        self.assertEqual(inside.status[0], cal.OK)
        self.assertEqual(beyond.status[0], cal.OUTSIDE_PITCH)
        self.assertTrue(np.isnan(beyond.x[0]))
        payload = dict(image_points=to_pixels(pitch).tolist(), pitch_points=pitch, court_length=100, court_width=64)
        self.assertEqual((cal.calibration_from_payload(payload).pitch.length, cal.calibration_from_payload(payload).pitch.width), (100, 64))
        default = cal.calibration_from_payload(dict(image_points=to_pixels(CORNERS).tolist(), pitch_points=CORNERS))
        self.assertEqual((default.pitch.length, default.pitch.width), (105.0, 68.0))

    def test_extrapolated_points_need_explicit_permission_in_the_compatibility_method(self):
        c = fit_clean([[0, 0], [52.5, 0], [0, W], [52.5, W]])
        far = to_pixels([[95.0, 30.0]])[0]
        self.assertEqual(c.transform_point_validated(far), (None, cal.EXTRAPOLATED))
        value, reason = c.transform_point_validated(far, allow_extrapolated=True)
        self.assertIsNone(reason)
        self.assertAlmostEqual(value[0], 95.0, places=1)

    def test_a_consistently_mislabelled_set_is_not_detectable_and_the_report_says_so(self):
        mirrored = [[L - x, y] for x, y in CORNERS]
        c = cal.fit_calibration(to_pixels(CORNERS), mirrored)
        self.assertIn("not all", cal.assess(c)["pairing_note"])
        err, _ = errors(c, truth_points())
        self.assertGreater(err.mean(), 10.0)

    def test_sensitivity_is_reported(self):
        s = cal.assess(fit_clean(LANDMARKS))["sensitivity"]
        self.assertGreater(s["median_m_per_px"], 0)
        self.assertGreaterEqual(s["max_m_per_px"], s["median_m_per_px"])

    def test_points_that_do_not_determine_a_homography_are_rejected_however_many_there_are(self):
        """Points on one line fix a homography only along that line. Four on a line and one beside it leave it free."""
        edge = [[16.5, 54.16], [16.5, 41.312], [16.5, 26.688], [16.5, 13.84]]          # the edge of the penalty area
        beside = [[52.5, 24.85], [52.5, 43.15], [0.0, 0.0]]
        five = edge + beside[:1]                                                        # a set that a user saved on real footage
        self.assertEqual(self.code(to_pixels(five), five), "degenerate_points")
        six = edge + [[16.5, 34.0]] + beside[:1]
        self.assertEqual(self.code(to_pixels(six), six), "degenerate_points")
        # The fit that used to be accepted is arbitrary: clicks moved by a pixel give positions far apart.
        rng = np.random.default_rng(0)
        spread = []
        for _ in range(12):
            H, _ = cv2.findHomography(to_pixels(five) + rng.normal(scale=1.0, size=(5, 2)), np.float64(five), 0)
            spread.append(cal._apply(H, to_pixels([[40.0, 50.0]]))[0][0])
        spread = np.array(spread)
        self.assertGreater(np.linalg.norm(spread[:, None] - spread[None], axis=2).max(), 5.0)
        # Two points away from the line are enough, and the result is then accurate.
        good = edge + beside[:2]
        err, _ = errors(fit_clean(good), truth_points())
        self.assertLess(err.max(), 0.01)
        self.assertLess(errors(fit_clean(edge[:3] + beside), truth_points())[0].max(), 0.01)


class ProjectedMarkings(unittest.TestCase):
    def test_markings_cover_the_standard_pitch_and_leave_out_areas_that_do_not_fit(self):
        lines = cal.pitch_markings(cal.PitchSpec())
        pts = np.concatenate(lines)
        self.assertTrue(((pts >= -1e-9) & (pts <= [L + 1e-9, W + 1e-9])).all())
        self.assertEqual(len(lines), 5 + 1 + 2 * (3 + 1 + 3))           # outline and halfway line, centre circle, two ends
        for line in lines:                                              # no polyline jumps: consecutive points are close
            self.assertLess(np.linalg.norm(np.diff(line, axis=0), axis=1).max(), 1.5)
        arc_ends = [l for l in lines if len(l) > 2 and abs(np.linalg.norm(l[0] - [11, W / 2]) - 9.15) < 1e-6 and abs(l[0][0] - 16.5) < 1e-6]
        self.assertEqual(len(arc_ends), 1)                              # the penalty arc starts on the edge of the penalty area
        small = cal.pitch_markings(cal.PitchSpec(length=40, width=20))
        self.assertEqual(len(small), 5 + 1 + 2 * 3)                     # no penalty areas (they need a width over 40.32 m); the goal areas still fit

    def test_image_markings_are_the_pitch_markings_seen_through_the_calibration(self):
        c = fit_clean(LANDMARKS)
        drawn = cal.markings_in_image(c, None, (1920, 1080))
        self.assertGreater(len(drawn), 10)
        back = np.concatenate([cal._apply(c.H, np.array(line))[0] for line in drawn])
        truth = np.concatenate(cal.pitch_markings(c.pitch))
        gap = np.linalg.norm(back[:, None] - truth[None], axis=2).min(axis=1)
        self.assertLess(gap.max(), 0.2)                                 # image points are rounded to a tenth of a pixel
        shifted = cal.markings_in_image(c, np.array([[1, 0, 25.0], [0, 1, -10.0], [0, 0, 1]]), (1920, 1080))
        self.assertTrue(np.allclose(np.array(shifted[0]) - np.array(drawn[0]), [25.0, -10.0], atol=0.11))

    def test_markings_behind_the_camera_are_not_drawn(self):
        # A camera standing on the pitch: the part of the pitch behind it must not be drawn as lines across the image.
        G = np.array([[8.0, 0, 0], [0, 0.5, 300], [0, 0.012, 0.2]])      # horizon inside the pitch
        pitch = [[40, 10], [60, 10], [60, 50], [40, 50], [50, 30], [45, 20]]
        img = cal._apply(G, np.array(pitch, float))[0]
        c = cal.fit_calibration(img, pitch)
        for line in cal.markings_in_image(c, None, (1920, 1080)):
            p = np.c_[cal._apply(c.H, np.array(line))[0], np.ones(len(line))] @ G.T
            self.assertTrue((p[:, 2] > 0).all())


if __name__ == "__main__":
    unittest.main()
