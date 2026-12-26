"""Stationary field landmarks during a known moving shot and conservative fallbacks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import calibration as cal, camera, pan, run


class PanningShot(unittest.TestCase):
    def setUp(self):
        self.size = (900, 1280)
        self.times = np.arange(49) / 25.
        self.motion = camera.CameraMotion.static(len(self.times))
        self.points = np.array([[0., 0], [105, 0], [105, 68], [0, 68], [52.5, 0], [52.5, 68], [16.5, 13.84], [88.5, 54.16]])
        self.payloads = {"0": dict(pitch_points=self.points.tolist(), image_points=(self.points*12+[10, 42]).tolist())}
        self.fits = run.build_calibrations(self.payloads, self.motion)[0]
        self.fit = self.fits[0]
        self.lines = cal.pitch_markings(self.fit.pitch, step=.28)
        # The pitch moves 240 pixels while the camera estimate accumulates a 5 px bias.
        self.motion.matrix[:, 0, 2] = self.times * (235 / self.times[-1])

    def image(self, frame):
        image = np.full((*self.size, 3), (40, 120, 52), np.uint8)
        for line in self.lines:
            points = np.rint(line*12 + [10-5*frame, 42]).astype(np.int32)
            cv2.polylines(image, [points], False, (237, 240, 236), 2, cv2.LINE_AA)
        return image

    def measure(self, times=None):
        raw = run.Raw(len(self.times), *self.size[::-1], self.motion, {}, [], [])
        with tempfile.TemporaryDirectory() as path, patch.object(run, "load_raw", return_value=raw), \
                patch.object(cv2, "VideoCapture") as capture:
            source = capture.return_value
            source.grab.side_effect = [True]*raw.n + [False]
            source.retrieve.side_effect = lambda: (True, self.image(source.grab.call_count-1))
            records = [json.dumps(dict(frame=i, detections=[], tracks=[])) for i in range(raw.n)]
            (Path(path) / "frames.jsonl").write_text("\n".join(records), encoding="utf-8")
            return pan.measure("local", Path(path), self.payloads, self.times if times is None else times, run.Control())

    def test_stationary_landmarks_move_less_and_original_camera_is_unchanged(self):
        before = self.motion.matrix.copy()
        evidence = self.measure()
        corrected, summary = pan.for_pitch(self.motion, evidence, self.fits)
        self.assertGreaterEqual(summary["anchors"], 4)
        self.assertLess(summary["after_px"], summary["before_px"])
        # A stationary interior point, tested between line measurements.
        ids = np.arange(27, 48, 6)
        observed = np.column_stack([760-5*ids, np.full(len(ids), 400)])
        err = lambda m: np.linalg.norm(m.map_to_reference(ids, observed)-[760, 400], axis=1)
        self.assertLess(err(corrected).mean(), .55 * err(self.motion).mean())
        np.testing.assert_array_equal(self.motion.matrix, before)
        np.testing.assert_array_equal(corrected.usable, self.motion.usable)
        self.assertEqual(corrected.state, self.motion.state)
        self.assertEqual(pan.for_pitch(self.motion, None, self.fits), (self.motion, None))

    def test_missing_markings_crowds_and_large_corrections_are_rejected(self):
        image = self.image(48)
        args = (self.motion.from_reference(48) @ self.fit.H_inv, self.fit.pitch, self.lines)
        self.assertIsNone(pan._candidate(image, *args, [[0, 0, 1280, 900]]))
        image[:] = [40, 120, 52]
        self.assertIsNone(pan._candidate(image, *args, []))
        samples = np.tile([0., 0., 1., 0., 1., 1.], (100, 1))
        samples[:, :2] = np.linspace([50, 50], [1200, 850], 100)
        samples[:, 4] = np.arange(100) % 4
        self.assertFalse(pan._supported(samples, self.size, 60))
        self.assertFalse(pan._bounded(np.array([[1., 0, 13], [0, 1, 0], [0, 0, 1]]), self.size))

    def test_cuts_lost_frames_and_timestamp_gaps_split_the_schedule(self):
        self.motion.state[9] = camera.LOST_TRACKING
        self.motion.segment[25:] = 1
        self.motion.segments = [dict(id=0, start=0, end=24), dict(id=1, start=25, end=48)]
        times = self.times.copy()
        times[18:] += 1.
        plan = pan._plan(self.motion, self.fits, times)
        self.assertEqual({(a, b) for _, a, b, _ in plan.values()}, {(0, 8), (10, 17), (18, 24)})
        self.assertNotIn(9, plan)
        self.assertNotIn(25, plan)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.measure(np.zeros_like(times))

    def test_recalibration_disables_old_warps_and_corrupt_frames_fail_closed(self):
        evidence = self.measure()
        self.assertTrue(evidence["shots"])
        changed = cal.fit_calibration(self.fit.image_points + 1, self.fit.pitch_points)
        motion, summary = pan.for_pitch(self.motion, evidence, {0: changed})
        self.assertEqual(summary["corrected_frames"], 0)
        self.assertEqual(summary["skipped_shots"], ["0"])
        np.testing.assert_array_equal(motion.matrix, self.motion.matrix)
        f = int(next(iter(evidence["shots"]["0"]["warps"])))
        self.motion.state[f] = camera.LOST_TRACKING
        with self.assertRaisesRegex(ValueError, "saved shot"):
            pan.for_pitch(self.motion, evidence, self.fits)

    def test_unsupported_interval_does_not_inherit_a_nearby_correction(self):
        candidate = pan._candidate
        calls = []

        def interrupted(*args):
            calls.append(True)
            return None if len(calls) == 6 else candidate(*args)

        with patch.object(pan, "_candidate", side_effect=interrupted):
            evidence = self.measure()
        corrected, summary = pan.for_pitch(self.motion, evidence, self.fits)
        self.assertGreater(summary["corrected_frames"], 0)
        np.testing.assert_array_equal(corrected.matrix[24:37], self.motion.matrix[24:37])
