import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_matches import compare, continuity, movement


def frame(i, tid, shot=0):
    box = [0, 0, 10, 22]
    return dict(frame=i, camera=dict(segment=shot),
                detections=[dict(cls="player", conf=.9, xyxy=box)],
                tracks=[] if tid is None else [dict(track_id=tid, xyxy=box)])


class MatchMetrics(unittest.TestCase):
    def test_ambiguous_links_gaps_and_cuts_are_not_switches(self):
        rows = [frame(0, 1), frame(1, 2), frame(2, 3), frame(3, None), frame(4, 3),
                frame(5, 1, 1), frame(6, 4, 1)]
        rows[2]["detections"] *= 2
        stats = continuity(rows, {"1", "3", "4"}, len(rows))
        self.assertEqual(stats["person_observations"], 6)
        self.assertEqual(stats["gaps"], 1)
        self.assertEqual(stats["adjacent_isolated_links"], 2)
        self.assertEqual(stats["id_change_flags"], 2)
        self.assertEqual(stats["flags_crossing_player_official_roles"], 1)
        self.assertEqual(stats["flags_per_1000_links"], 1000)

    def test_missing_link_denominator_and_truncated_input(self):
        rows = [frame(0, 1), frame(1, 2)]
        rows[1]["detections"][0]["conf"] = .39
        self.assertIsNone(continuity(rows, {}, 2)["flags_per_1000_links"])
        with self.assertRaisesRegex(ValueError, "frame count"):
            continuity(rows, {}, 3)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            continuity(rows[1:], {}, 1)

    def test_pool_by_observed_player_time_and_keep_coverage_separate(self):
        report = dict(player_table=[
            dict(status="measured", observed_seconds=3, observed_distance_m=9, max_speed_kmh=15, sprints=0),
            dict(status="measured", observed_seconds=7, observed_distance_m=1, max_speed_kmh=3, sprints=0),
            dict(status="insufficient_observation", observed_seconds=1, observed_distance_m=None)],
            motion_coverage=dict(observations=10, distances=9, speeds=7))
        result = movement(report)
        self.assertAlmostEqual(result["pooled_kmh"], 3.6)
        self.assertEqual(result["metres_per_player_minute"], 60)
        self.assertEqual(result["measured_tracks"], 2)
        self.assertEqual(result["player_tracks"], 3)
        self.assertEqual(result["speed_fraction"], .7)
        self.assertEqual(result["distance_fraction"], .9)


def fixture(root, source, fps, jersey=None, policy="same"):
    (root / "raw").mkdir(parents=True, exist_ok=True)
    contact = dict(scale=2, retry_scale=1.5, confidence=.4, appearance_limit=.3)
    association = dict(policy=policy, frame_rate=fps, w_iou=.5, w_app=.5,
                       cosine_distance_limit=.5, contact_resolution=contact)
    stages = dict(tracker="tracker", detector=dict(weights_sha256="one"), appearance=dict(weights_sha256="two"),
                  calibration="calibrated", camera="camera", movement="movement", jersey=jersey, association=association)
    manifest = dict(input=dict(sha256=source, width=100, height=100, frames=1),
                    config=dict(visible_digits=False), stages=stages, timeline=dict(fps=fps, irregular=False))
    report = dict(frame_count=1, jersey=dict(status="not_run"), players={}, player_table=[],
                  pitch=[105, 68], camera=dict(usable_fraction=1), calibration=dict(segments={}),
                  motion_coverage=dict(observations=0, speeds=0, distances=0))
    checks = {}
    for name, value in (("manifest.json", manifest), ("report.json", report), ("raw/frames.jsonl", frame(0, None))):
        data = json.dumps(value).encode()
        (root / name).write_bytes(data)
        checks[name] = hashlib.sha256(data).hexdigest()
    (root / "checksums.json").write_text(json.dumps(checks), encoding="utf-8")


class MatchComparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a, self.b = Path(temp.name) / "a", Path(temp.name) / "b"
        fixture(self.a, "first", 25)
        fixture(self.b, "second", 30)

    def test_different_frame_rates_and_no_measurements(self):
        result = compare(self.a, self.b)
        self.assertEqual(result["second"]["fps"], 30)
        for field in ("observed_metres", "pooled_kmh", "peak_kmh", "speed_fraction", "distance_fraction"):
            self.assertIsNone(result["first"]["movement"][field])

    def test_reject_same_source_or_changed_analysis_settings(self):
        with self.assertRaisesRegex(ValueError, "same recording"):
            compare(self.a, self.a)
        fixture(self.b, "second", 30, jersey="enabled")
        with self.assertRaisesRegex(ValueError, "jersey"):
            compare(self.a, self.b)
        fixture(self.b, "second", 30, policy="different")
        with self.assertRaisesRegex(ValueError, "settings"):
            compare(self.a, self.b)

    def test_reject_stale_artifact(self):
        (self.b / "raw/frames.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "checksum"):
            compare(self.a, self.b)
