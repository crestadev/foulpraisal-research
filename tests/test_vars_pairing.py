"""Contract checks for the incident-keyed VARS comparison; no footage required."""

import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_vars import compare, pair_rows, resolve_views


def row(n: int, label: int, score: float) -> dict:
    return dict(incident=f"valid/action_{n}", label=label, p_foul=score,
                decision=int(score >= 0.5), status="ok")


class VarsPairingTests(unittest.TestCase):
    def setUp(self):
        self.ref = [row(0, 1, .81), row(1, 0, .12)]
        self.vars = [row(1, 0, .50), row(0, 1, .43)]

    def test_join_reordered_rows_and_threshold_tie(self):
        pairs = pair_rows(self.ref, self.vars)
        self.assertEqual([p["vars_p_foul"] for p in pairs], [.43, .5])
        self.assertEqual([p["vars_decision"] for p in pairs], [0, 1])

    def test_paired_report_from_keyed_scores(self):
        report = compare(pair_rows(self.ref, self.vars))
        self.assertEqual(report["cohort_size"], 2)
        self.assertEqual(report["metrics"]["vars"]["confusion_matrix"], [[0, 1], [1, 0]])
        self.assertEqual(report["v7c_minus_vars"]["balanced_accuracy"], 1)
        self.assertEqual(report["v7c_minus_vars"]["roc_auc"], 1)
        self.assertEqual(report["v7c_minus_vars"]["macro_f1"], 1)
        self.assertEqual(report["unique_correct_decisions"], {"vars": 0, "v7c": 2})

    def test_incomplete_duplicate_and_extra_ids_rejected(self):
        for rows in (self.vars[:1], self.vars + [self.vars[0]], self.vars + [row(2, 0, .2)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                pair_rows(self.ref, rows)

    def test_values_must_match_labels_scores_and_status(self):
        for overrides in (dict(label=1), dict(status="failed"), dict(p_foul=float("nan")),
                          dict(p_foul=1.1), dict(decision=0)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                pair_rows(self.ref, [self.vars[0] | overrides, self.vars[1]])

    def test_annotation_cohort_keeps_between_and_requires_all_views(self):
        with tempfile.TemporaryDirectory() as folder:
            valid = Path(folder)
            action = valid / "action_0"
            action.mkdir()
            clips = [action / f"clip_{i}.mp4" for i in range(3)]
            for clip in clips:
                clip.touch()
            ann = dict(Offence="Between", Clips=[{"Url": p.stem} for p in reversed(clips)])
            ref = self.ref[0] | {"views": 3}
            self.assertEqual(resolve_views(valid, ref, ann), clips)
            with self.assertRaisesRegex(ValueError, "label"):
                resolve_views(valid, ref, ann | {"Offence": "No offence"})
            clips[1].unlink()
            with self.assertRaisesRegex(ValueError, "Video view"):
                resolve_views(valid, ref, ann)
