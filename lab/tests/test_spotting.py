"""Window coverage and proposal logic. Fabricated score sequences test the rule, never football accuracy."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import foul, spotting
from service.pipeline import movement as mv, run


def series(scores):
    return [dict(index=i, segment=0, time_s=i * 1.5 + 1.5, start=30 * i, end=30 * i + 59, foul_score=p)
            for i, p in enumerate(scores)]


class WindowTests(unittest.TestCase):
    def test_ninety_minutes_including_opening_and_final_whistle(self):
        rows, coverage = spotting.plan(mv.Timeline.from_fps(25, 135000))
        self.assertEqual(len(rows), 3599)
        self.assertEqual(coverage["covered_frames"], 135000)
        self.assertEqual(coverage["skipped"], [])
        self.assertEqual((rows[0]["start"], rows[-1]["end"]), (0, 134999))
        self.assertTrue(all(len(set(r["samples"])) == 16 for r in rows))

    def test_variable_timing_and_off_stride_tail(self):
        t = np.r_[np.arange(90) / 30, 3.0 + np.arange(93) / 20]
        rows, coverage = spotting.plan(mv.Timeline.from_timestamps(t + 2))
        self.assertEqual(rows[0]["end"], 89)
        self.assertEqual(rows[2]["start"], 90)
        self.assertEqual(rows[-1]["samples"][-1], len(t) - 1)
        self.assertEqual(coverage["covered_frames"], len(t))
        self.assertLess(rows[-1]["start_s"] - rows[-2]["start_s"], spotting.STRIDE_S)
        self.assertTrue(all(r["start"] <= r["end"] for r in rows))

    def test_timestamp_gaps_never_become_continuous_play(self):
        t = np.r_[np.arange(120) / 25, 8 + np.arange(10) / 25, 15 + np.arange(120) / 25]
        rows, coverage = spotting.plan(mv.Timeline.from_timestamps(t))
        self.assertEqual(len(coverage["gaps"]), 2)
        self.assertEqual(coverage["skipped"], [dict(start=120, end=129)])
        self.assertEqual(coverage["covered_frames"], 240)
        self.assertTrue(all(r["end"] < 120 or r["start"] >= 130 for r in rows))
        with self.assertRaises(ValueError):
            spotting.plan(mv.Timeline.from_fps(10, 15))

    def test_forward_read_matches_individual_clip_sampling_and_rejects_early_eof(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "video.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (64, 48))
            for i in range(197):
                writer.write(np.full((48, 64, 3), (5, 40, i), dtype=np.uint8))
            writer.release()
            control = run.Control()
            rows, _ = spotting.plan(mv.video_timeline(path, control))
            with patch.object(cv2, "VideoCapture", wraps=cv2.VideoCapture) as opened:
                samples = list(spotting.clips(path, rows, control))
                opened.assert_called_once()
            for row, rgb in zip(rows, samples, strict=True):
                np.testing.assert_array_equal(rgb, foul.sample(path, row["samples"], control.check))
            longer, _ = spotting.plan(mv.Timeline.from_fps(24, 250))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                list(spotting.clips(path, longer, control))
            control.cancel_event.set()
            with self.assertRaises(run.Cancelled):
                mv.video_timeline(path, control)
            with self.assertRaises(run.Cancelled):
                next(spotting.clips(path, rows, control))


class PeakTests(unittest.TestCase):
    def test_opening_and_end_peaks_survive_with_time_order_independent_ranks(self):
        rows = series([.5] + [.1] * 8 + [.95])
        self.assertEqual(spotting.select_peaks(rows), [9, 0])
        self.assertEqual([rows[i]["rank"] for i in (0, 9)], [2, 1])
        self.assertEqual(rows[3]["reason"], "below_threshold")

    def test_suppression_prefers_the_strongest_and_ties_are_deterministic(self):
        rows = series([.1] * 4 + [.9, .9, .1, .1, .88, .1, .1, .85] + [.1] * 6)
        self.assertEqual(spotting.select_peaks(rows), [4, 11])
        self.assertEqual(rows[5]["reason"], "not_peak")
        self.assertEqual(rows[8]["reason"], "nearby_peak")
        self.assertEqual(spotting.select_peaks(rows), [4, 11])

    def test_high_flat_scores_or_little_context_are_not_events(self):
        for scores, reason in [([.92] * 100, "low_contrast"), ([.99, .1, .1], "insufficient_context"),
                               ([.4999] + [.1] * 10, "below_threshold")]:
            rows = series(scores)
            self.assertEqual(spotting.select_peaks(rows), [])
            self.assertEqual(rows[0]["reason"], reason)

    def test_review_context_does_not_cross_gaps_or_emit_synthetic_decisions(self):
        rows = series([.1, .1, .9, .1, .1, .1, .1])
        rows[2]["segment"] = 1
        self.assertEqual(spotting.select_peaks(rows), [])
        self.assertIsNone(rows[2]["baseline"])
        rows[2]["segment"] = 0
        self.assertEqual(spotting.select_peaks(rows, synthetic=True), [])
        self.assertTrue(all(r["reason"] == "synthetic" and r["foul_votes"] is None for r in rows))
