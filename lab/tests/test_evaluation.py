"""Hand-computable generated events only. No clips, estimates or training runs."""
import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.evaluation import Cohort, Event, align, evaluate, intervals, metrics


def fixture(*times):
    matches = []
    for i, events in enumerate(times, 1):
        matches.append(dict(match_id=f"game-{i}", video_id=f"{i:012x}", sha256=f"{i:064x}",
                            source_ref=f"fixture-{i}", permission_ref="fixture-only", annotation_ref=f"labels-{i}",
                            halves=[dict(start_s=10, end_s=2710), dict(start_s=3000, end_s=5700)],
                            events=[dict(event_id=f"e{j}", time_s=t) for j, t in enumerate(events)]))
    return dict(protocol="full-match-001", cohort_id="unit-test", prior_match_ids=[], prior_video_sha256=[],
                split_audit_ref="generated", authorised=True, match_disjoint_verified=True,
                blinded_complete_annotations=True, matches=matches)


def peaks(*times):
    return [dict(index=i, time_s=t, foul_score=0.8) for i, t in enumerate(times)]


class Eligibility(unittest.TestCase):
    def test_explicit_negative_match_allowed_but_unlabelled_is_not(self):
        data = fixture([])
        self.assertEqual(Cohort(**data).matches[0].events, [])
        del data["matches"][0]["events"]
        with self.assertRaises(ValueError):
            Cohort(**data)

    def test_no_duplicate_match_alias_recording_or_prior_overlap(self):
        for key, val in [("match_id", "GAME-1"), ("video_id", f"{1:012x}"), ("sha256", f"{1:064x}")]:
            data = fixture([], [])
            data["matches"][1][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                Cohort(**data)
        for key, val in [("prior_match_ids", ["GAME-1"]), ("prior_video_sha256", [f"{1:064x}"]),
                         ("authorised", False), ("match_disjoint_verified", 1), ("blinded_complete_annotations", False),
                         ("split_audit_ref", ""), ("threshold", .4), ("matches", [])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                Cohort(**{**fixture([]), key: val})

    def test_reject_duplicate_invalid_and_non_play_events(self):
        for labels in [[12, 12], [-1], [2710], [2900], [5700], [float("nan")], [float("inf")]]:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                Cohort(**fixture(labels))
        data = fixture([10, 3000])
        data["matches"][0]["events"][1]["event_id"] = "E0"
        with self.assertRaises(ValueError):
            Cohort(**data)

    def test_short_overlapping_or_unordered_halves_fail(self):
        for end in [2000, 3001]:
            data = fixture([])
            data["matches"][0]["halves"][0]["end_s"] = end
            with self.assertRaises(ValueError):
                Cohort(**data)


class EventMetrics(unittest.TestCase):
    def test_assignment_matches_exhaustive_search_on_small_schedules(self):
        schedules = [s for n in range(4) for s in itertools.combinations(range(5), n)]
        for times, predicted in itertools.product(schedules, repeat=2):
            events = [Event(event_id=f"e{i}", time_s=t) for i, t in enumerate(times)]
            pairs = [(e.time_s, p["time_s"]) for e, p in align(events, peaks(*predicted), 2) if e and p]
            possible = [(n, -sum(abs(a - b) for a, b in zip(left, right)))
                        for n in range(min(len(times), len(predicted)) + 1)
                        for left in itertools.combinations(times, n) for right in itertools.permutations(predicted, n)
                        if all(abs(a - b) <= 2 for a, b in zip(left, right))]
            self.assertEqual((len(pairs), -sum(abs(a - b) for a, b in pairs)), max(possible))

    def test_multiple_claims_minimum_error_first_and_ties_resolve_early(self):
        for times, expected in [([20, 23], 23), ([21, 23], 21)]:
            report = evaluate(Cohort(**fixture(times)), {"game-1": peaks(22)})
            self.assertEqual([r["reference_s"] for r in report["ledger"] if r["outcome"] == "TP"], [expected])
            self.assertEqual(report["primary"]["fn"], 1)

    def test_half_boundaries_tolerance_and_excluded_breaks(self):
        report = evaluate(Cohort(**fixture([10, 2680, 3000])), {"game-1": peaks(2999, 13, 2683.001, 5700, 6)})
        m = report["primary"]
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["excluded_alerts"]), (1, 1, 2, 3))
        self.assertAlmostEqual(m["false_alerts_per_hour"], 2 / 3)
        self.assertEqual(m["mean_abs_error_s"], 3)
        self.assertEqual([s["tp"] for s in report["sensitivity"]], [0, 2])
        self.assertIsNone(report["intervals"])

    def test_no_cross_half_pair_even_with_no_break(self):
        data = fixture([2709])
        data["matches"][0]["halves"][1]["start_s"] = 2710
        report = evaluate(Cohort(**data), {"game-1": peaks(2710)})
        self.assertEqual(report["primary"]["fp"], 1)
        self.assertEqual(report["primary"]["fn"], 1)

    def test_zero_denominators_are_unavailable_never_perfect(self):
        for times, alerts, expected in [([], [], (None, None, None)), ([30], [], (None, 0, 0)), ([], [20], (0, None, 0))]:
            p = evaluate(Cohort(**fixture(times)), {"game-1": peaks(*alerts)})["primary"]
            self.assertEqual((p["precision"], p["recall"], p["f1"]), expected)

    def test_pool_by_exposure_and_resample_whole_matches(self):
        c = Cohort(**fixture([30, 70], []))
        r = evaluate(c, {"game-1": peaks(31, 70), "game-2": peaks(20)})
        self.assertEqual(len(r["ledger"]), 3)
        self.assertAlmostEqual(r["primary"]["precision"], 2 / 3)
        self.assertAlmostEqual(r["primary"]["f1"], .8)
        self.assertAlmostEqual(r["primary"]["false_alerts_per_hour"], 1 / 3)
        self.assertEqual(r["intervals"], intervals(r["matches"]))
        self.assertEqual(r["intervals"]["precision"]["bounds"], [0, 1])
        self.assertEqual(r["intervals"]["recall"]["bounds"], [1, 1])
        self.assertLess(r["intervals"]["recall"]["valid_draws"], 10000)
        self.assertIsNone(intervals([metrics(0, 0, 0, 5400)] * 2)["precision"]["bounds"])

    def test_missing_or_unregistered_match_blocks_summary(self):
        for candidates in [{}, {"game-1": [], "other": []}]:
            with self.assertRaises(ValueError):
                evaluate(Cohort(**fixture([])), candidates)
