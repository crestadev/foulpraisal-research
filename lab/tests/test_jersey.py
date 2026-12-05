import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.jersey import inference as jr

lomo, train, rules = jr.research()
ORIGINAL = os.environ.get("FOULPRAISAL_ORIGINAL_AI")


def jpeg_crops(n, seed):
    rng = np.random.default_rng(seed)
    raws = []
    for _ in range(n):
        h, w = int(rng.integers(70, 140)), int(rng.integers(30, 70))
        base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(base).save(buf, "JPEG", quality=90)
        raws.append(buf.getvalue())
    return raws, [Image.open(io.BytesIO(r)).convert("RGB") for r in raws]


def research_logits(spec, raws):
    import torch
    model = train.build_model(None, 0.4, 42, spec.head)
    model.load_state_dict(torch.load(spec.path, map_location="cpu", weights_only=True), strict=True)
    with ThreadPoolExecutor(2) as pool:
        return train.score(model, pool, {"t": raws}, train.transforms_for(False, (256, 128)), torch.device("cpu"), 64, spec.head)["t"]


class Selection(unittest.TestCase):
    def test_fold_must_be_explicit_and_valid(self):
        for args in (("whole_number", None), ("digit_head", "5"), ("nonsense", "4")):
            with self.assertRaises(ValueError):
                jr.select_model(*args)
        with self.assertRaises(ValueError):
            jr.select_model("historical", "4", original_ai=".")
        spec = jr.select_model("colour_augmented_digit_head", "6")
        self.assertEqual((spec.fold, spec.head, spec.width, spec.study), ("6", "digits", 20, "jersey-colour-001"))
        self.assertIn("matches 4, 9", spec.fitting_exposure)
        self.assertIn("Match 6 was held out", spec.fitting_exposure)

    def test_nine_research_specs_have_published_hashes(self):
        specs = [jr.select_model(r, f) for r in jr.STUDIES for f in jr.FOLDS]
        self.assertEqual(len(specs), 9)
        self.assertTrue(all(len(s.expected_sha256 or "") == 64 for s in specs))


@unittest.skipUnless(jr.select_model("whole_number", "4").path.is_file(), "private research checkpoints are not present")
class Checkpoints(unittest.TestCase):
    def test_every_research_checkpoint_loads_strictly_with_verified_hash(self):
        for recipe in jr.STUDIES:
            for fold in jr.FOLDS:
                m = jr.JerseyModel(jr.select_model(recipe, fold))
                self.assertEqual(m.sha256, m.spec.expected_sha256)
                self.assertEqual(m.description()["architecture"], "torchvision efficientnet_b0")

    def test_hash_mismatch_is_refused(self):
        spec = jr.select_model("digit_head", "4")
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "w.pt"
            data = bytearray(spec.path.read_bytes())
            data[-9] ^= 1
            bad.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                jr.JerseyModel(jr.ModelSpec(spec.recipe, spec.fold, bad, spec.expected_sha256, spec.head, spec.width, spec.fitting_exposure, spec.study))

    def test_missing_published_hash_is_refused(self):
        spec = jr.select_model("digit_head", "4")
        with self.assertRaises(ValueError):
            jr.JerseyModel(jr.ModelSpec(spec.recipe, spec.fold, spec.path, None, spec.head, spec.width, spec.fitting_exposure, spec.study))

    def test_parity_with_research_scoring_on_identical_inputs(self):
        raws, images = jpeg_crops(7, seed=1)
        seen = []
        for recipe in jr.STUDIES:
            for fold in jr.FOLDS:
                spec = jr.select_model(recipe, fold)
                ours = jr.JerseyModel(spec).number_logits(images)
                self.assertTrue(np.array_equal(ours, research_logits(spec, raws)), spec.label)
                seen.append(ours[0])
        self.assertGreater(len({a.tobytes() for a in seen}), 8)  # different weights give different outputs

    @unittest.skipUnless(ORIGINAL, "FOULPRAISAL_ORIGINAL_AI not set")
    def test_historical_parity_with_replay_construction(self):
        import torch
        from torchvision import models, transforms
        spec = jr.select_model("historical", original_ai=ORIGINAL)
        m = jr.JerseyModel(spec)
        ck = torch.load(spec.path, weights_only=True, map_location="cpu")
        ref = models.efficientnet_b0(weights=None)
        ref.classifier = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(1280, ck["num_classes"]))
        ref.load_state_dict(ck["model_state_dict"], strict=True)
        ref.to(memory_format=torch.channels_last).eval()
        tfm = transforms.Compose([transforms.Resize(ck["input_size"]), transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        raws, images = jpeg_crops(5, seed=2)
        with torch.inference_mode():
            expected = ref(torch.stack([tfm(im) for im in images]).contiguous(memory_format=torch.channels_last)).float().numpy()
        self.assertTrue(np.array_equal(m.number_logits(images), expected))

    def test_decisions_and_ranks_match_the_registered_research_computation(self):
        raws, images = jpeg_crops(40, seed=3)
        for recipe, fold in (("whole_number", "4"), ("digit_head", "6"), ("colour_augmented_digit_head", "9")):
            spec = jr.select_model(recipe, fold)
            reader = jr.JerseyReader(jr.JerseyModel(spec))
            stored = jr.positions_for(40, 25)
            stored_logits = research_logits(spec, [raws[i] for i in stored])
            for arm in jr.ARMS:
                result = reader.read_tracklet(images, arm)
                self.assertEqual(result.frame_positions, lomo.uniform_indices(40, arm))
                for label in (1, 7, result.candidate_number):
                    rank = lomo.track_rank(stored_logits, {"frames": 40, "label": label}, arm, 25)
                    q = jr.mean_probability(stored_logits[[stored.index(i) for i in lomo.uniform_indices(40, arm)]])
                    self.assertEqual(rank, 1 + int((q > q[label]).sum()))
                top = [e["number"] for e in result.top_k]
                self.assertNotIn(0, top)
                chosen = stored_logits[[stored.index(i) for i in lomo.uniform_indices(40, arm)]]
                q = jr.mean_probability(chosen)
                expected = {-1: "unreadable", -2: "abstain"}.get(jr.decide(q), "number")
                self.assertEqual(result.status, expected)
                self.assertAlmostEqual(result.confidence, float(q[result.candidate_number]), places=5)

    def test_results_are_advisory_recorded_and_serialisable(self):
        _, images = jpeg_crops(30, seed=4)
        spec = jr.select_model("digit_head", "9")
        result = jr.JerseyReader(jr.JerseyModel(spec)).read_tracklet(images, 5)
        d = result.to_dict()
        json.dumps(d, allow_nan=False)
        self.assertTrue(d["advisory"])
        self.assertFalse(d["overwrites_track_id"])
        self.assertEqual((d["model"]["recipe"], d["model"]["fold"], d["frame_budget"], d["frames_used"], d["mode"]), ("digit_head", "9", 5, 5, "offline_registered"))
        self.assertEqual(d["model"]["checkpoint_sha256"], spec.expected_sha256)
        self.assertIn("kit", d["model"]["fitting_exposure"] + d["notice"])
        self.assertIn("kit_and_number_in_fit_together", d["published_evidence"])
        self.assertEqual(jr.JerseyReader(jr.JerseyModel(spec)).read_tracklet(images, "full").frames_used, 30)

    def test_online_is_causal_and_labelled(self):
        _, images = jpeg_crops(12, seed=5)
        reader = jr.JerseyReader(jr.JerseyModel(jr.select_model("whole_number", "6")))
        online = reader.read_online(images[:10], 5)
        self.assertEqual(online.mode, "causal_online")
        self.assertEqual(online.frame_positions, lomo.uniform_indices(10, 5))
        self.assertTrue(any("Causal online" in w for w in online.warnings))
        self.assertEqual(reader.read_tracklet(images, 5).mode, "offline_registered")


class DecisionLogic(unittest.TestCase):
    """These feed constructed log-probabilities to the decision code. They test decisions, not model inference."""

    def result(self, q):
        class FakeModel:
            spec = jr.select_model("whole_number", "4")
            def description(self):
                return dict(recipe="constructed-test-input")
        return jr.JerseyReader(FakeModel()).result_from_logits(np.log(np.asarray(q))[None], [0], 1, 1, "offline_registered")

    def distribution(self, top, number=12, zero=0.0):
        q = np.full(100, (1 - top - zero) / 98)
        q[number], q[0] = top, zero
        return q / q.sum()

    def test_unreadable_abstain_and_number_are_distinct(self):
        self.assertEqual(self.result(self.distribution(0.20)).status, "unreadable")
        low = self.result(self.distribution(0.50))
        self.assertEqual((low.status, low.number, low.candidate_number), ("abstain", None, 12))
        high = self.result(self.distribution(0.90))
        self.assertEqual((high.status, high.number), ("number", 12))

    def test_invalid_class_zero_is_never_a_candidate(self):
        r = self.result(self.distribution(0.30, number=12, zero=0.65))
        self.assertNotEqual(r.status, "number")
        self.assertEqual(r.candidate_number, 12)
        self.assertNotIn(0, [e["number"] for e in r.top_k])
        self.assertGreater(r.class_zero_probability, 0.6)
        self.assertTrue(any("class zero" in w for w in r.warnings))

    def test_budget_positions(self):
        self.assertEqual(jr.positions_for(40, 1), [19])
        self.assertEqual(len(jr.positions_for(40, 25)), 25)
        self.assertEqual(jr.positions_for(3, 5), [0, 1, 2])
        self.assertEqual(jr.positions_for(40, "full"), list(range(40)))
        self.assertEqual(set(jr.positions_for(40, 5)) <= set(jr.positions_for(40, 25)), True)

    def test_registered_thresholds_are_not_modified(self):
        self.assertEqual((jr.REGISTERED_LOW, jr.REGISTERED_HIGH), (0.35, 0.60))
        self.assertEqual(jr.decide(self.distribution(0.9, 33)), 33)


if __name__ == "__main__":
    unittest.main()
