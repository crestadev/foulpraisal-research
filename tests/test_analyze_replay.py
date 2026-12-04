"""Cross-check the exported aggregate tables without requiring the private dataset."""

import csv
import json
import unittest
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results/validation-analysis-001"


class ReferenceAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((RESULTS/"analysis.json").read_text(encoding="utf-8"))

    def test_strata_reconcile_with_reference_matrix(self):
        overall = self.result["performance"]["confusion_matrix"]
        self.assertEqual(overall, [[20, 14], [94, 283]])
        strata = self.result["by_views"].values()
        for actual in range(2):
            for decision in range(2):
                combined = sum(s["confusion_matrix"][actual][decision] for s in strata)
                self.assertEqual(combined, overall[actual][decision])

    def test_pairwise_disagreements_reconcile_with_vote_counts(self):
        votes = self.result["vote_counts"]
        total = sum(int(k)*(4-int(k))*n for k, n in votes.items())
        self.assertEqual(sum(votes.values()), self.result["performance"]["n"])
        self.assertEqual(sum(r["different_decisions"] for r in self.result["head_pairs"]), total)

    def test_threshold_direction_and_reference_result(self):
        with (RESULTS/"validation-thresholds.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([float(r["threshold"]) for r in rows], [k/20 for k in range(1, 20)])
        recalls = [float(r["no_foul_recall"]) for r in rows]
        self.assertEqual(recalls, sorted(recalls))
        recalls = [float(r["foul_recall"]) for r in rows]
        self.assertEqual(recalls, sorted(recalls, reverse=True))
        self.assertAlmostEqual(float(rows[9]["balanced_accuracy"]), self.result["performance"]["balanced_accuracy"])


if __name__ == "__main__":
    unittest.main()
