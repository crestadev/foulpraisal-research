import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import camera as cam

W, H = 1920, 1080


def canvas(seed, width=W + 1400, height=H):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (height, width, 3), dtype=np.uint8), (0, 0), 2.0)


CANVAS = canvas(2)


def pan_frames(steps, start=0, source=CANVAS):
    x, frames = start, []
    for s in steps:
        frames.append(np.ascontiguousarray(source[:, int(x):int(x) + W]))
        x += s
    return frames


def true_offsets(steps):
    return -np.cumsum([0] + list(steps[:-1]))


# A camera that pans, tilts and zooms about a fixed point: the scene moves by the homography K_t R_t K_0^-1.
PW, PH, FOCAL = 1280, 720, 1500.0
PTZ_CANVAS = canvas(7, PW + 1600, PH + 600)
ORIGIN = np.array([800.0, 300.0])


def ptz_matrix(pan_deg, tilt_deg=0.0, zoom=1.0):
    """Reference image coordinates to the image coordinates of the turned and zoomed camera."""
    K0 = np.array([[FOCAL, 0, PW / 2], [0, FOCAL, PH / 2], [0, 0, 1]])
    K = np.array([[FOCAL * zoom, 0, PW / 2], [0, FOCAL * zoom, PH / 2], [0, 0, 1]])
    a, b = np.radians(pan_deg), np.radians(tilt_deg)
    Ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return K @ Rx @ Ry @ np.linalg.inv(K0)


def ptz_frames(poses, source=PTZ_CANVAS):
    shift = np.array([[1, 0, -ORIGIN[0]], [0, 1, -ORIGIN[1]], [0, 0, 1.0]])
    truth = [ptz_matrix(*p) for p in poses]
    return [cv2.warpPerspective(source, G @ shift, (PW, PH), flags=cv2.INTER_LINEAR) for G in truth], truth


GRID = np.array([[x, y] for x in np.linspace(100, PW - 100, 7) for y in np.linspace(80, PH - 80, 5)])


def reference_error(motion, truth):
    """Per frame: RMS distance in reference pixels between the estimated and the true position of a grid of frame points."""
    out = []
    for t, G in enumerate(truth):
        if not motion.usable[t]:
            out.append(np.nan)
            continue
        est = cam._apply(motion.matrix[t], GRID)
        true = cam._apply(np.linalg.inv(G), GRID)
        out.append(float(np.sqrt(((est - true) ** 2).sum(1).mean())))
    return np.array(out)


class StationaryAndPans(unittest.TestCase):
    def test_stationary_camera_stays_at_zero_and_ok(self):
        m = cam.estimate_camera_motion(pan_frames([0] * 40))
        self.assertTrue(np.all(np.abs(m.offset) < 0.05))
        self.assertEqual(set(m.state[1:]), {cam.OK})

    def test_small_and_large_pans_are_recovered_cumulatively(self):
        for step in (3, 8):
            steps = [step] * 60
            m = cam.estimate_camera_motion(pan_frames(steps))
            self.assertEqual(m.state_counts(), {cam.OK: 59, cam.REFERENCE: 1})
            self.assertLess(np.abs(m.offset[:, 0] - true_offsets(steps)).max(), 0.3, step)
            self.assertLess(np.abs(m.offset[:, 1]).max(), 0.3)

    def test_subpixel_pan_is_not_suppressed(self):
        frames = [cv2.warpAffine(CANVAS, np.float32([[1, 0, -0.4 * t], [0, 1, 0]]), (CANVAS.shape[1], H))[:, 100:100 + W] for t in range(50)]
        m = cam.estimate_camera_motion(frames)
        self.assertLess(abs(m.offset[-1, 0] - (-0.4 * 49)), 0.5)

    def test_changing_pan_directions(self):
        steps = [5] * 20 + [-4] * 20 + [2] * 20
        frames = pan_frames(steps, start=300)
        m = cam.estimate_camera_motion(frames)
        self.assertLess(np.abs(m.offset[:, 0] - true_offsets(steps)).max(), 0.4)
        self.assertEqual(len(m.segments), 1)

    def test_records_of_the_translation_only_model_still_load(self):
        offsets = np.column_stack([-3.0 * np.arange(10), np.zeros(10)])
        m = cam.CameraMotion(offsets, [cam.REFERENCE] + [cam.OK] * 9, [None] * 10, np.zeros(10, int), np.ones(10), np.full(10, 99), np.zeros(10),
                             [dict(id=0, start=0, end=9, started_by="start", calibration_valid=True)])
        self.assertTrue(np.allclose(m.to_reference(4, [100.0, 50.0]), [112.0, 50.0]))
        self.assertTrue(np.allclose(m.map_to_reference([4, 9], [[100.0, 50.0], [0.0, 0.0]]), [[112.0, 50.0], [27.0, 0.0]]))


class PanTiltZoom(unittest.TestCase):
    """The scene of a turning, zooming camera moves by a homography, which a translation cannot follow."""

    def check(self, poses, limit_px):
        frames, truth = ptz_frames(poses)
        m = cam.estimate_camera_motion(frames)
        err = reference_error(m, truth)
        self.assertEqual(len(m.segments), 1, m.segments)
        self.assertTrue(m.usable.all(), m.state_counts())
        self.assertLess(np.nanmax(err), limit_px)
        return m, err

    def test_pan_with_perspective_change_stays_one_shot(self):
        self.check([(0.3 * t, 0.0, 1.0) for t in range(50)], 1.0)

    def test_zoom_is_followed_instead_of_ending_the_shot(self):
        self.check([(0.0, 0.0, 1.0 + 0.01 * t) for t in range(40)], 1.0)

    def test_pan_tilt_and_zoom_together_and_back(self):
        out = [(0.25 * t, -0.05 * t, 1.0 + 0.006 * t) for t in range(40)]
        m, err = self.check(out + out[::-1], 1.5)
        self.assertLess(err[-1], 1.0)   # the camera is back where it started

    def test_a_point_of_the_scene_keeps_its_reference_coordinates(self):
        poses = [(0.3 * t, 0.02 * t, 1.0 + 0.004 * t) for t in range(40)]
        frames, truth = ptz_frames(poses)
        m = cam.estimate_camera_motion(frames)
        world = np.array([[700.0, 400.0]])
        ref = np.array([m.to_reference(t, cam._apply(G, world)[0]) for t, G in enumerate(truth)])
        self.assertLess(np.abs(ref - world).max(), 1.0)

    def test_still_camera_does_not_drift_over_a_long_shot(self):
        frames = pan_frames([0] * 150)
        m = cam.estimate_camera_motion(frames)
        self.assertLess(np.abs(m.offset).max(), 0.05)
        self.assertLess(m.uncertainty_px.max(), 0.1)


class MovingPlayersAndStationaryPlayers(unittest.TestCase):
    def moving_players_frames(self, steps):
        frames, boxes = pan_frames(steps), []
        rng = np.random.default_rng(3)
        patches = [rng.integers(0, 255, (300, 120, 3), dtype=np.uint8) for _ in range(10)]
        for t, f in enumerate(frames):
            f = f.copy()
            boxes_t = []
            for i, p in enumerate(patches):
                x, y = 250 + 150 * i + 3 * t * (1 if i % 2 else -1), 300 + 25 * i
                f[y:y + 300, x:x + 120] = p
                boxes_t.append((x, y, x + 120, y + 300))
            frames[t] = f
            boxes.append(boxes_t)
        return frames, boxes

    def test_moving_players_do_not_bias_the_estimate_with_or_without_boxes(self):
        steps = [3] * 40
        frames, boxes = self.moving_players_frames(steps)
        for provided in (boxes, None):
            m = cam.estimate_camera_motion(frames, provided)
            self.assertLess(np.abs(m.offset[:, 0] - true_offsets(steps)).max(), 0.5, provided is None)

    def test_stationary_world_point_is_constant_in_reference_coordinates(self):
        steps = [3] * 50
        m = cam.estimate_camera_motion(pan_frames(steps))
        world = np.array([900.0, 700.0])
        ref = np.array([m.to_reference(t, world + [-3 * t, 0]) for t in range(50)])
        self.assertLess(np.ptp(ref, axis=0).max(), 0.3)

    def test_static_overlay_graphics_do_not_capture_the_registration(self):
        """A scoreboard does not move with the scene. It must not be mistaken for a still camera."""
        steps = [4] * 40
        frames = [f.copy() for f in pan_frames(steps)]
        logo = np.random.default_rng(5).integers(0, 255, (160, 520, 3), dtype=np.uint8)
        for f in frames:
            f[60:220, 80:600] = logo
        m = cam.estimate_camera_motion(frames)
        self.assertTrue(m.usable.all(), m.state_counts())
        self.assertLess(np.abs(m.offset[:, 0] - true_offsets(steps)).max(), 0.5)


class ShotsAndFailureStates(unittest.TestCase):
    def test_camera_cut_starts_a_new_shot_without_a_calibration(self):
        steps = [3] * 30
        frames = pan_frames(steps) + pan_frames([3] * 20, source=canvas(11))
        m = cam.estimate_camera_motion(frames)
        self.assertEqual(len(m.segments), 2)
        start = m.segments[1]["start"]
        # A new shot is confirmed by consecutive frames that agree with each other, so it starts a few frames after the cut.
        self.assertTrue(30 <= start <= 30 + cam.CameraConfig().new_shot_frames, start)
        self.assertEqual(m.events[start], cam.CAMERA_CUT)
        self.assertEqual(list(m.segment[:30]), [0] * 30)
        self.assertEqual(set(m.segment[start:]), {1})
        self.assertFalse(m.usable[30:start].any())
        self.assertFalse(m.segments[1]["calibration_valid"])
        self.assertTrue(m.segments[0]["calibration_valid"])
        self.assertLess(np.abs(m.offset[:30, 0] - true_offsets(steps)).max(), 0.3)
        self.assertTrue(np.all(m.offset[start] == 0))
        self.assertLess(np.abs(m.offset[start:, 0] + 3 * np.arange(len(frames) - start)).max(), 0.3)

    def test_insufficient_background_is_reported_then_recovered_against_the_keyframe(self):
        steps = [3] * 45
        frames = pan_frames(steps)
        for t in range(20, 25):
            frames[t] = np.full_like(frames[t], 128)
        m = cam.estimate_camera_motion(frames)
        self.assertEqual(m.state[20:25], [cam.INSUFFICIENT_FEATURES] * 5)
        self.assertTrue(np.isnan(m.offset[20:25]).all())
        self.assertTrue(np.isnan(m.matrix[20:25]).all())
        self.assertFalse(m.usable[20:25].any())
        self.assertEqual(m.state[25], cam.OK)
        self.assertLess(np.abs(m.offset[25:, 0] - true_offsets(steps)[25:]).max(), 0.5)
        self.assertEqual(len(m.segments), 1)

    def test_frames_fully_covered_by_player_boxes_are_insufficient(self):
        frames = pan_frames([3] * 30)
        boxes = [[(0, 0, W, H)] if 10 <= t < 14 else [] for t in range(30)]
        m = cam.estimate_camera_motion(frames, boxes)
        self.assertEqual(m.state[10:14], [cam.INSUFFICIENT_FEATURES] * 4)
        self.assertEqual(len(m.segments), 1)

    def test_long_loss_starts_a_new_shot_without_a_calibration(self):
        frames = pan_frames([3] * 45)
        boxes = [[(0, 0, W, H)] if 20 <= t < 26 else [] for t in range(45)]
        m = cam.estimate_camera_motion(frames, boxes, config=cam.CameraConfig(max_gap_frames=3))
        self.assertEqual(len(m.segments), 2)
        self.assertEqual(m.segments[1]["started_by"], cam.LOST_TRACKING)
        self.assertFalse(m.segments[1]["calibration_valid"])
        self.assertIn(cam.LOST_TRACKING, m.state)
        self.assertGreaterEqual(m.segments[1]["start"], 26)

    def test_confidence_is_zero_when_unusable_and_positive_when_ok(self):
        frames = pan_frames([3] * 30)
        frames[10] = np.full_like(frames[10], 128)
        m = cam.estimate_camera_motion(frames)
        self.assertEqual(m.confidence[10], 0.0)
        self.assertTrue(np.all(m.confidence[usable_ok(m)] > 0.5))


def usable_ok(m):
    return np.array([s == cam.OK for s in m.state])


if __name__ == "__main__":
    unittest.main()
