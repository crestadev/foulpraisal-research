"""Check the prospective lock against published records without opening any private data."""
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import unittest


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class ExternalJerseyProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = read_json("experiments/jersey-external-001/protocol.json")

    def test_external_arms_are_the_nine_verified_epoch15_readers(self):
        readers = self.protocol["readers"]
        weights = readers["weights_sha256"]
        self.assertEqual(set(weights), {"lomo", "digit", "colour"})
        for study, fold_weights in weights.items():
            summary = read_json(f"results/jersey-{study}-001/summary.json")
            self.assertEqual(summary["epochs"], readers["refit_epoch"])
            expected = {game: fold["weights_epoch15_sha256"] for game, fold in summary["folds"].items()}
            self.assertEqual(fold_weights, expected)
            self.assertEqual(sorted(fold_weights), readers["fold_order"])
        self.assertEqual(len({h for model in weights.values() for h in model.values()}), 9)

    def test_known_exposures_and_both_historical_policies_are_locked(self):
        partitions = read_json("experiments/jersey-independent-001/cohort.json")["matches"]
        excluded = self.protocol["cohort"]["excluded_soccernet_games"]
        self.assertEqual(set(excluded), {g for games in partitions.values() for g in games})
        readers, scoring = self.protocol["readers"], self.protocol["scoring"]
        old = read_json("experiments/jersey-independent-001/protocol.json")
        self.assertEqual(readers["historical_checkpoint_sha256"], old["checkpoint_sha256"])
        self.assertEqual(scoring["unknown_below"], old["decisions"]["unknown_below"])
        self.assertEqual(scoring["numeric_at_least"], old["decisions"]["number_at_least"])
        blob = (ROOT / readers["probe_file"]).read_bytes()
        self.assertEqual(hashlib.sha256(blob).hexdigest(), readers["probe_file_sha256"])
        probe = json.loads(blob)
        self.assertEqual(readers["probe_source_sha256"], probe["rules_source_sha256"])
        self.assertEqual(readers["historical_checkpoint_sha256"], probe["checkpoint"])
        self.assertEqual(scoring["historical_probe_unreadable_at_least"], probe["fit"]["probe"]["threshold"])
        self.assertIsNone(scoring["abstention"])
        self.assertEqual(scoring["unknown_label"], -1)

    def test_match_targets_cover_the_stated_planning_scenarios(self):
        p = self.protocol["planning"]
        c = self.protocol["confirmation"]
        cohort = self.protocol["cohort"]
        z = NormalDist().inv_cdf(1 - c["one_sided_alpha"]) + NormalDist().inv_cdf(p["target_marginal_power"])
        for group, floor in (("kit", "primary_lower_bound_floor"), ("overall", "guard_lower_bound_floor")):
            distance = p[f"assumed_true_{group}_difference"] - c[floor]
            n = math.ceil((z * p[f"assumed_sd_{group}_match_difference"] / distance)**2)
            target = cohort[f"minimum_matches_for_{group}_endpoint"]
            self.assertLessEqual(n, target)
            self.assertLessEqual(target, cohort["match_target"])
