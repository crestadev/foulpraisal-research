import json
import hashlib
from math import comb
from pathlib import Path
import unittest

from scripts.build_jersey_cohort import PROTOCOL, public_hash
from scripts.score_jersey_study import lower_delta, lower_successes


class IndependentJerseyResults(unittest.TestCase):
    def test_public_metrics_match_the_registered_cohort_and_paired_counts(self):
        out=Path(__file__).resolve().parents[1]/"results/jersey-independent-001"
        summary=json.loads((out/"summary.json").read_text())
        supplement=json.loads((out/"readback.json").read_text())
        cohort=json.loads((PROTOCOL.parent/"cohort.json").read_text())
        cfg=json.loads(PROTOCOL.read_text())
        self.assertEqual(summary["cohort_sha256"],public_hash(cohort))
        self.assertEqual(supplement["registered_result_sha256"],hashlib.sha256((out/"summary.json").read_bytes()).hexdigest())
        n=cohort["evaluation_tracklets"]
        panel=cohort["timing_panel"]
        self.assertEqual(summary["requests"],len(cfg["arms"])*(n+2*panel))
        self.assertEqual(summary["requests"],sum(r["requests"] for r in supplement["session_coverage"]))
        for arm,row in supplement["compared_with_full"].items():
            self.assertEqual(row["frames"],summary["timing"][arm]["first_pass_frame_reads"])
        for label,comparison in summary["comparisons"].items():
            arm,reference=label.split("_minus_")
            cells=comparison["paired_cells"]
            self.assertEqual(sum(r["n"] for r in cells),n)
            for r in cells:
                self.assertEqual(r["n"],sum(r[k] for k in ("gain","loss","both_correct","both_wrong")))
            self.assertAlmostEqual(comparison["one_sided_95_lower"],lower_delta(cells,cfg["criteria"]["alpha"]))
            observed=summary["performance"][arm]["mean"]["accuracy"]-summary["performance"][reference]["mean"]["accuracy"]
            self.assertAlmostEqual(observed,comparison["weighted_accuracy_difference"])
            self.assertEqual(comparison["all_gates_pass"],all(comparison["gates"].values()))

    def test_exact_count_bound_covers_small_finite_populations(self):
        N,n,alpha=9,4,.1
        for K in range(N+1):
            failure=0
            for x in range(max(0,n-(N-K)),min(n,K)+1):
                if lower_successes(N,n,x,alpha)>K:
                    failure+=comb(K,x)*comb(N-K,n-x)/comb(N,n)
            self.assertLessEqual(failure,alpha+1e-12)
