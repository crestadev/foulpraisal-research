"""Synthetic controls for the read-only temporal jersey comparison."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_jersey_alignment as align
from service.jersey import visible


def shirt(dx=0, dy=0):
    image = np.full((100, 54), 235, np.uint8)
    cv2.putText(image, "37", (16, 39), cv2.FONT_HERSHEY_SIMPLEX, .6, 30, 2, cv2.LINE_AA)
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (54, 100), borderValue=235)


def sample(i, dx=0, dy=0, *, segment=0, confidence=.9, stamp=None):
    return align.Observation(i, i/25 if stamp is None else stamp, segment, confidence, shirt(dx, dy))


class AlignmentTests(unittest.TestCase):
    def test_recovers_motion_at_native_size(self):
        np.testing.assert_allclose(align.register(shirt(), shirt(2.5, -1.5)), (2.5, -1.5), atol=.25)
        burst = [sample(0, -4, 1), sample(1), sample(2, 3, -2)]
        before = [s.green.copy() for s in burst]
        views, (unaligned, aligned) = align.fuse(burst)
        self.assertEqual(set(views), set(align.ARMS))
        self.assertGreater(unaligned, 10)
        self.assertLess(aligned, unaligned/10)
        for arm, image in views.items():
            self.assertEqual(image.shape, before[0].shape)
            if arm.startswith("aligned"):
                self.assertLess(np.mean(np.abs(image-before[1])), 1.)
        for s, original in zip(burst, before):
            np.testing.assert_array_equal(s.green, original)

    def test_flat_foreign_and_out_of_range_patches_fail(self):
        blank = np.full_like(shirt(), 240)
        for a, b in ((blank, shirt()), (shirt(), blank), (shirt(), shirt(17)),
                     (shirt(), cv2.resize(shirt(), (54, 74)))):
            self.assertIsNone(align.register(a, b))

    def test_temporal_outlier_does_not_paint_a_stroke(self):
        stack = np.full((3, 32, 28), 225, np.float32)
        stack[0, 2:20, 10:12] = 20
        stack[1] -= 2
        fused = align.robust_mean(stack, np.median(stack, axis=0))
        self.assertGreaterEqual(fused.min(), 223)
        self.assertLessEqual(fused.max(), 225)

    def test_bursts_do_not_overlap_or_repeat_source_pixels(self):
        groups = align.Bursts(3, 25, .4)
        used = []
        for i, dx in enumerate([-3, 0, 3, -2, 1, 4, -3, 0, 3]):
            result = groups.push(1, sample(i, dx))
            if result:
                used.append([s.frame for s in result[0]])
        self.assertEqual(used, [[0, 1, 2], [3, 4, 5]])

    def test_no_alignment_across_cut_gap_low_score_or_track_change(self):
        for last in (sample(2, 2, segment=1), sample(3, 2), sample(2, 2, stamp=.22),
                     sample(2, 2, confidence=.399), sample(2, 0)):
            groups = align.Bursts(3, 25, .4)
            groups.push(1, sample(0, -2))
            groups.push(1, sample(1))
            self.assertIsNone(groups.push(2, sample(2, 2)))
            self.assertIsNone(groups.push(1, last))
            self.assertEqual(groups.attempts, 0)

    def test_summary_keeps_alternate_votes_separate(self):
        def record(num, primary, alternate):
            return dict(visible_digits=dict(status="number" if num else "abstain", number=num, support=primary),
                        visible_digits_alternate=dict(support=alternate))
        report = align._summary({"1": record(37, 8, 0), "2": record(None, 5, 4)}, {"1": 37}, False)
        self.assertEqual(report["max_support_on_unresolved"], 5)
        self.assertEqual(report["retained"], 1)
        self.assertEqual(report["additional"], [])


class LocalReplayTests(unittest.TestCase):
    @unittest.skipUnless(visible.available(), "Requires the existing local font")
    def test_read_only_replay_and_provenance_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root/"videos"/"012345abcdef"
            job = root/"jobs"/"abc123def456"
            out = job/"out"
            video.mkdir(parents=True)
            (out/"raw").mkdir(parents=True)

            def write(path, value):
                path.write_text(json.dumps(value), encoding="utf-8")

            def snapshot():
                return {p: (p.stat().st_mtime_ns, align.sha256_file(p)) for p in root.rglob("*") if p.is_file()}

            source = video/"source.avi"
            source.write_bytes(b"synthetic test fixture for a mock decoder")
            digest = align.sha256_file(source)
            info = dict(id=video.name, ext=".avi", sha256=digest, authorisation_acknowledged=True)
            write(video/"meta.json", info)
            write(job/"job.json", dict(type="analysis", status="succeeded", video_id=video.name))
            times = [i/25 for i in range(6)]
            write(out/"manifest.json", dict(input=dict(sha256=digest), config=dict(player_conf=.4),
                                            timeline=dict(fps=25, t=times)))
            write(out/"raw/teams.json", {"1": dict(team=1)})
            settings = visible.VisibleDigits({}, [], .4).finish({})
            write(out/"raw/jersey.json", dict(visible_digits=settings, tracks={
                "1": dict(frames=6, visible_digits=dict(status="abstain", number=None))}))
            lines, frames = [], []
            for i, dx in enumerate([-2, 0, 2, 3, 1, -3]):
                frame = np.zeros((120, 70, 3), np.uint8)
                frame[10:110, 8:62] = shirt(dx)[:, :, None]
                frames.append((True, frame))
                box = [0 if i == 0 else 8, 10, 62, 110]
                lines.append(json.dumps(dict(frame=i, t=times[i], width=70, height=120, camera=dict(segment=0),
                                             tracks=[dict(track_id=1, xyxy=box, conf=.9)])))
            (out/"raw/frames.jsonl").write_text("\n".join(lines), encoding="utf-8")
            write(out/"checksums.json", {p.relative_to(out).as_posix(): align.sha256_file(p)
                                         for p in out.rglob("*") if p.is_file()})
            original = snapshot()
            with patch.object(align.cv2, "VideoCapture") as decoder:
                decoder.return_value.read.side_effect = frames + [(False, None)]
                report = align.compare(job, details=True)
                self.assertEqual(report["matched_groups"], 1)
                self.assertEqual(report["groups_on_unresolved"], 1)
                self.assertTrue(all(not v["suggestions"] for v in report["arms"].values()))
                decoder.return_value.release.assert_called_once()
            self.assertEqual(snapshot(), original)
            write(video/"meta.json", dict(info, authorisation_acknowledged=False))
            with self.assertRaisesRegex(ValueError, "authorization"):
                align.compare(job)
            write(video/"meta.json", info)
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "recording"):
                align.compare(job)
            write(out/"raw/teams.json", {})
            with self.assertRaisesRegex(ValueError, "checksum"):
                align.compare(job)
