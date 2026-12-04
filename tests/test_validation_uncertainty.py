import unittest

import numpy as np

from scripts.validation_uncertainty import bootstrap, metric_values


class TestUncertainty(unittest.TestCase):
    def test_tied_scores_half_auc_and_step_average_precision(self):
        m = metric_values(np.array([0.5]), np.array([3]), np.array([1]))
        self.assertEqual(m["roc_auc"], 0.5)
        self.assertEqual(m["foul_average_precision"], 0.75)
        self.assertEqual(m["no_foul_average_precision"], 0.25)
        self.assertEqual(m["foul_recall"], 1.0)
        self.assertTrue(np.isnan(m["no_foul_precision"]))

    def test_perfect_separation_and_repeatability(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0., 0.4, 0.6, 1.])
        for m in bootstrap(labels, scores, 30, 17).values():
            self.assertEqual((m["estimate"], m["lower"], m["upper"]), (1, 1, 1))
            self.assertEqual(m["defined_draws"], 30)
        scores = np.array([0., 0.8, 0.4, 1.])
        self.assertEqual(bootstrap(labels, scores, 30, 17), bootstrap(labels, scores, 30, 17))

    def test_single_class_is_invalid(self):
        with self.assertRaises(ValueError):
            bootstrap(np.array([0, 0]), np.array([0.5, 0.1]), 30, 17)
