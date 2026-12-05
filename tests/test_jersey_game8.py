import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts import jersey_game8_rules as rules
from scripts.analyze_jersey_game8 import bin_reliability, cross_fit, load_tracks, top_metrics, within_quality
from scripts.capture_jersey_game8 import quality
from scripts.check_jersey_game8_exposure import exposure, fitting_support


class JerseyGame8Diagnosis(unittest.TestCase):
    def test_cutoff_edges_invalid_class_and_three_destinations(self):
        q = np.zeros((6, 100))
        q[:, 1] = [.34, .35, .59, .60, .2, .2]
        q[:, 2:] = ((1 - q[:, 1])/98)[:, None]
        q[4:] = 0.
        q[4:, 0] = [.65, .33]
        q[4:, 1:] = ((1-q[4:, 0])/99)[:, None]
        self.assertEqual(rules.cutoffs(q, .35, .60).tolist(), [-1,-2,-2,1,-2,-1])
        m = rules.metrics(np.array([1,1,1,1,-1,-1]), rules.cutoffs(q, .35, .60))
        self.assertEqual((m["correct"], m["explicit_unreadable"], m["abstentions"]), (2,2,3))
        self.assertEqual(m["coverage"], .5)
        self.assertEqual(rules.separate_decision(q[:3], np.array([.39,.40,.6]), .4,.6).tolist(), [1,-2,-1])

    def test_rank_temperature_plurality_ties_and_quality_weights(self):
        q = np.array([[.1,.2,.7],[.4,.1,.5]])
        adjusted = rules.temperature(q, .6)
        np.testing.assert_array_equal(np.argsort(q), np.argsort(adjusted))
        self.assertEqual(rules.plurality([7,8,8,7]), 7)
        known = top_metrics(q, np.array([2,1]))
        self.assertEqual(known["top_k_correct"]["1"], 1)
        self.assertEqual(known["top_k_correct"]["3"], 2)
        constant = np.array([[20,40,.02,.1]]*2)
        mean, _, weighted = rules.five_features(q, constant)
        np.testing.assert_allclose(mean, weighted)
        self.assertIsNone(within_quality(np.ones(6), np.ones(6, dtype=bool)))
        self.assertEqual(quality(Image.new("RGB",(7,8))), (7,8,0.,0.))

    def test_out_of_fold_scores_for_a_block_ignore_its_own_labels(self):
        rng = np.random.default_rng(21)
        n = 50
        q = rng.dirichlet(np.ones(5), size=n)
        x = np.column_stack((q.max(axis=1), rng.normal(size=(n,5))))
        y = np.tile([1,2,-1,3,4,-1,1,2,3,4], 5)
        folds = np.repeat(np.arange(5),10)
        idx = folds == 0
        a = cross_fit(q,x,q,y,folds)
        changed = y.copy()
        changed[idx] = np.roll(changed[idx],1)
        b = cross_fit(q,x,q,changed,folds)
        for name in rules.RULES:
            np.testing.assert_array_equal(a[0][name][idx], b[0][name][idx])
        for result in (1,2):
            np.testing.assert_allclose(a[result][idx], b[result][idx])
        for name in a[3]:
            np.testing.assert_allclose(a[3][name][idx], b[3][name][idx])
        self.assertEqual(sum(row["scored"] for row in a[4]), n)

    def test_frozen_inference_and_reliability_endpoint(self):
        p = np.zeros((1,100))
        p[0,7] = 1
        feature = [[10,20,.01,.1]]
        self.assertEqual(rules.predict_frozen({"rule":"historical","fit":{}}, p, feature), 7)
        p[:]=0
        p[0,0]=1
        self.assertIsNone(rules.predict_frozen({"rule":"historical","fit":{}}, p, feature))
        with self.assertRaises(ValueError):
            rules.predict_frozen({"rule":"historical","fit":{}}, p * 0, feature)
        cal = bin_reliability(np.array([0.,1.]), np.array([False,True]))
        self.assertEqual(cal["ece"], 0.)
        self.assertEqual(cal["bins"][-1]["n"], 1)
        self.assertIsNone(cal["bins"][1]["observed"])

    def test_missing_cache_cannot_start_analysis(self):
        with TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            load_tracks(Path(d))

    def test_exposure_separates_seen_numbers_and_counts_every_winner(self):
        train = {str(i): label for i, label in enumerate([7]*10 + [9]*9 + [-1])}
        support = fitting_support(train)
        self.assertEqual(sum(support.values()), 17)
        self.assertNotIn(-1, support)
        confusions = dict(by_number=[dict(label=7, n=3, correct=2), dict(label=40, n=2, correct=0)],
                          directed_errors=[dict(truth=7, winner=9, count=1), dict(truth=40, winner=9, count=1),
                                           dict(truth=40, winner=41, count=1)])
        out = exposure(support, confusions)
        groups = out["known_tracks_by_number_exposure"]
        self.assertEqual(dict(groups["seen_number"]), dict(numbers=1, tracks=3, five_correct=2))
        self.assertEqual(dict(groups["unseen_number"]), dict(numbers=1, tracks=2, five_correct=0))
        self.assertEqual(out["winners_on_known_tracks"], dict(seen_number=4, unseen_number=1))
        confusions["directed_errors"].pop()
        with self.assertRaises(ValueError):
            exposure(support, confusions)


if __name__ == "__main__":
    unittest.main()
