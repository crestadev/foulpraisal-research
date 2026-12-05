import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import camera as cam

W, H = 1920, 1080


def canvas(seed, width=W + 1400):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (H, width, 3), dtype=np.uint8), (0, 0), 2.0)


CANVAS = canvas(2)


def pan_frames(steps, start=0, source=CANVAS):
    x, frames = start, []
    for s in steps:
        frames.append(np.ascontiguousarray(source[:, int(x):int(x) + W]))
        x += s
    return frames


def true_offsets(steps):
    return -np.cumsum([0] + list(steps[:-1]))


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
        steps = [0.4] * 50
        frames = [cv2.warpAffine(CANVAS, np.float32([[1, 0, -0.4 * t], [0, 1, 0]]), (CANVAS.shape[1], H))[:, 100:100 + W] for t in range(50)]
        m = cam.estimate_camera_motion(frames)
        self.assertLess(abs(m.offset[-1, 0] - (-0.4 * 49)), 0.5)

    def test_changing_pan_directions(self):
        steps = [5] * 20 + [-4] * 20 + [2] * 20
        frames = pan_frames(steps, start=300)
        m = cam.estimate_camera_motion(frames)
        self.assertLess(np.abs(m.offset[:, 0] - true_offsets(steps)).max(), 0.4)
        self.assertEqual(len(m.segments), 1)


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


class FailureStates(unittest.TestCase):
    def test_zoom_ends_the_calibrated_segment(self):
        frames = pan_frames([0] * 6)
        for t in range(30):
            s = 1 + 0.003 * t
            cw, ch = W / s, H / s
            crop = CANVAS[int((H - ch) / 2):int((H + ch) / 2), 700 + int((W - cw) / 2):700 + int((W + cw) / 2)]
            frames.append(cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR))
        m = cam.estimate_camera_motion(frames)
        self.assertIn(cam.ZOOM_OR_PERSPECTIVE, m.events)
        self.assertGreater(len(m.segments), 1)
        self.assertTrue(m.segments[0]["calibration_valid"])
        self.assertFalse(any(s["calibration_valid"] for s in m.segments[1:]))
        first = m.events.index(cam.ZOOM_OR_PERSPECTIVE)
        self.assertLessEqual(first, 6 + 8)

    def test_camera_cut_starts_a_new_uncalibrated_segment(self):
        steps = [3] * 30
        frames = pan_frames(steps) + pan_frames([3] * 20, source=canvas(11))
        m = cam.estimate_camera_motion(frames)
        self.assertEqual(m.events[30], cam.CAMERA_CUT)
        self.assertEqual(list(m.segment[:30]), [0] * 30)
        self.assertEqual(set(m.segment[30:]), {1})
        self.assertFalse(m.segments[1]["calibration_valid"])
        self.assertLess(np.abs(m.offset[:30, 0] - true_offsets(steps)).max(), 0.3)
        self.assertTrue(np.all(m.offset[30] == 0))

    def test_insufficient_background_is_reported_then_recovered_against_the_last_good_frame(self):
        steps = [3] * 45
        frames = pan_frames(steps)
        for t in range(20, 25):
            frames[t] = np.full_like(frames[t], 128)
        m = cam.estimate_camera_motion(frames)
        self.assertEqual(m.state[20:25], [cam.INSUFFICIENT_FEATURES] * 5)
        self.assertTrue(np.isnan(m.offset[20:25]).all())
        self.assertFalse(m.usable[20:25].any())
        self.assertEqual(m.state[25], cam.OK)
        self.assertLess(np.abs(m.offset[25:, 0] - true_offsets(steps)[25:]).max(), 0.5)
        self.assertEqual(len(m.segments), 1)

    def test_frames_fully_covered_by_player_boxes_are_insufficient(self):
        frames = pan_frames([3] * 30)
        boxes = [[(0, 0, W, H)] if 10 <= t < 14 else [] for t in range(30)]
        m = cam.estimate_camera_motion(frames, boxes)
        self.assertEqual(m.state[10:14], [cam.INSUFFICIENT_FEATURES] * 4)

    def test_long_loss_starts_a_new_segment_with_invalid_calibration(self):
        frames = pan_frames([3] * 45)
        for t in range(20, 25):
            frames[t] = np.full_like(frames[t], 128)
        m = cam.estimate_camera_motion(frames, config=cam.CameraConfig(max_gap_frames=3))
        self.assertEqual(len(m.segments), 2)
        self.assertEqual(m.segments[1]["started_by"], cam.LOST_TRACKING)
        self.assertFalse(m.segments[1]["calibration_valid"])
        self.assertIn(cam.LOST_TRACKING, m.state)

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
