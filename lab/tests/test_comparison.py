import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.api.app import ExperimentRequest, JerseyChoice
from service.api.jobs import pipeline_config
from service.jersey.comparison import compare_budget, primary_budget


class JerseyComparison(unittest.TestCase):
    def test_full_only_survives_validation_and_pipeline_configuration(self):
        choice = JerseyChoice(recipe="historical", arms=[], full=True)
        cfg = pipeline_config({"jersey": choice.model_dump()})
        self.assertEqual(cfg.jersey_arms, ())
        self.assertTrue(cfg.jersey_full)
        models = [choice, JerseyChoice(recipe="digit_head", fold="6")]
        self.assertEqual(ExperimentRequest(models=models, arms=[], full=True).arms, [])
        with self.assertRaises(ValueError):
            JerseyChoice(recipe="historical", arms=[])
        with self.assertRaises(ValueError):
            ExperimentRequest(models=models, arms=[])

    def test_each_budget_compares_only_usable_pairs(self):
        def model(label, candidate, status):
            return dict(label=label, tracks={"1": dict(arms={
                "1": dict(candidate_number=candidate, status="abstain"),
                "25": dict(candidate_number=10, status=status),
                "full": dict(status="unavailable")})})

        models = [model("A", 8, "unreadable"), model("B", 10, "abstain"), dict(label="C", tracks={})]
        self.assertEqual(primary_budget(["1", "25"]), "1")
        self.assertEqual(primary_budget(["full"]), "full")
        self.assertEqual(primary_budget(["1", "5", "25"]), "5")
        one = compare_budget(models, "1")
        self.assertTrue(one["disagreements"][0]["candidate_differs"])
        self.assertEqual(one["pairwise_agreement"]["A vs B"]["tracks"], 1)
        self.assertEqual(one["pairwise_agreement"]["A vs C"]["tracks"], 0)
        many = compare_budget(models, "25")
        self.assertTrue(many["disagreements"][0]["status_differs"])
        self.assertEqual(many["pairwise_agreement"]["A vs B"]["same_candidate"], 1)
        self.assertEqual(compare_budget(models, "full")["compared_tracks"], 0)


if __name__ == "__main__":
    unittest.main()
