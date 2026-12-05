import json
from pathlib import Path
import unittest

from scripts.build_jersey_cohort import public_hash


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


class ColourResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path("results/jersey-colour-001")
        cls.pair = read(folder/"comparison.json")
        cls.verification = read(folder/"verification.json")
        cls.summary = read(folder/"summary.json")
        cls.config = read("experiments/jersey-colour-001/protocol.json")

    def test_all_three_models_have_the_same_held_out_denominators_and_exhaustive_pairs(self):
        v = self.verification
        names = ("whole_number","digits","colour")
        for game, expected in {"4":(296,54,64,68), "6":(330,22,31,33), "9":(324,76,77,77)}.items():
            n, *counts = expected
            for pair, row in v["by_match"][game].items():
                a,b = pair.split("_to_")
                self.assertEqual((row["n"],row[a],row[b]), (n,counts[names.index(a)],counts[names.index(b)]))
                self.assertEqual(row["both"]+row["neither"]+row[a+"_only"]+row[b+"_only"], n)
        for pair, total in v["pooled"].items():
            for key, value in total.items():
                self.assertEqual(value, sum(f[pair][key] for f in v["by_match"].values()))
        self.assertEqual(v["pooled"]["digits_to_colour"], self.pair["pooled"]["all"]["5"]["top1"])

    def test_outcomes_follow_registered_margins_and_direction(self):
        comparison = self.pair
        cfg = self.config["registered_criteria"]
        pooled = comparison["pooled"]
        gates = comparison["registered_criteria"]
        def diff(group):
            r = pooled[group]["5"]["top1"]
            return 100*(r["colour"]-r["digits"])/r["n"]
        unseen = gates["unseen_kit"]
        by_match = unseen["by_match"].values()
        self.assertEqual(sum(r["n"] for r in by_match), 475)
        wins = sum(r["colour_only"] > r["digits_only"] for r in by_match)
        self.assertEqual(wins, unseen["matches_with_more_gains_than_losses"])
        self.assertAlmostEqual(diff("kit_absent_number_in_fit"), unseen["pooled_gain_points"])
        self.assertEqual(unseen["met"], diff("kit_absent_number_in_fit") >= cfg["kit_absent_gain_points"] and wins >= cfg["kit_absent_matches"])
        self.assertEqual(gates["overall_guard"]["met"], diff("all") >= cfg["overall_floor_points"])
        self.assertEqual(gates["supported"], unseen["met"] and gates["overall_guard"]["met"])
        absent = pooled["number_absent_from_fit"]["5"]["top1"]
        self.assertEqual(gates["absent_number"]["met"], absent["colour"]/absent["n"] >= cfg["absent_fraction"])

    def test_all_epoch_fingerprints_and_costs_match_the_fold_records(self):
        self.assertEqual(public_hash(self.config), self.verification["colour_protocol_sha256"])
        all_hashes = []
        for game, weights in self.verification["checkpoint_sha256"].items():
            self.assertEqual(len(weights), self.config["training"]["epochs"])
            fold = self.summary["folds"][game]
            self.assertEqual(weights[-1], fold["weights_epoch15_sha256"])
            self.assertEqual(fold["parameters"], self.verification["costs"]["colour"]["parameters"])
            self.assertAlmostEqual(self.verification["costs"]["colour"]["folds"][game]["fit_seconds"],fold["fit_seconds"])
            all_hashes.extend(weights)
        self.assertEqual(len(set(all_hashes)), 45)


if __name__ == "__main__":
    unittest.main()
