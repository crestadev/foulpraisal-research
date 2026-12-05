import hashlib
import json
import unittest

import numpy as np

from scripts import jersey_lomo as lomo
from scripts.build_jersey_cohort import public_hash
from scripts.measure_jersey_budgets import selected_indices


def fixture():
    """Three matches, two clips each: eight known players, one unreadable player and one ball labeled 1."""
    rows, crops = [], {}
    for game in lomo.GAMES:
        for clip in range(2):
            for track in range(10):
                key = str(len(rows) + 1)
                first = track < 4
                rows.append(dict(
                    id=key, game=game, sequence=f"S{game}{clip}", source_track=track,
                    role="ball" if track == 9 else "player", side=None if track == 9 else ("left" if first != bool(clip) else "right"),
                    token="1" if track == 9 else "x", half="1", start=clip*1000, stop=clip*1000+500,
                    label=-1 if track == 8 else 1 if track == 9 else (track + 1 if first else track + 10 + int(game)),
                    frames=3, historical="fit"))
                crops[key] = b"".join(hashlib.sha256(f"{key}-{j}".encode()).digest() for j in range(3))
    return rows, crops


class JerseyLeaveOneMatchOut(unittest.TestCase):
    def setUp(self):
        self.rows, self.crops = fixture()
        self.folds = lomo.build_folds(self.rows, "seed", .25)
        self.by_id = {r["id"]: r for r in self.rows}

    def test_folds_hold_out_one_match_and_keep_the_same_inner_tracklets(self):
        for game, fold in self.folds.items():
            lomo.check_fold(game, fold, self.rows, self.crops)
            self.assertEqual({self.by_id[k]["game"] for k in fold["held_out"]}, {game})
            self.assertNotIn(game, {self.by_id[k]["game"] for k in fold["fit"] + fold["inner"]})
            self.assertEqual(len(fold["held_out"]), 18)
            self.assertEqual((len(fold["fit"]), len(fold["inner"])), (24, 8))
            self.assertTrue(all(self.by_id[k]["role"] == "player" and self.by_id[k]["label"] > 0
                                for k in fold["fit"] + fold["inner"]))
        inner6 = [{k for k in self.folds[g]["inner"] if self.by_id[k]["game"] == "6"} for g in ("4", "9")]
        self.assertEqual(*inner6)

    def test_leakage_checks_refuse_shared_match_clip_tracklet_bytes_and_ineligible_tracks(self):
        fold = self.folds["4"]
        held, fitted, inner = fold["held_out"][0], fold["fit"][0], fold["inner"][0]
        ball = next(r["id"] for r in self.rows if r["role"] == "ball" and r["game"] == "6")
        unreadable = next(r["id"] for r in self.rows if r["label"] == -1 and r["game"] == "6")
        cases = [dict(fold, fit=fold["fit"] + [held]), dict(fold, fit=fold["fit"] + [inner]),
                 dict(fold, fit=fold["fit"] + [ball]), dict(fold, fit=fold["fit"] + [unreadable]),
                 dict(fold, held_out=fold["held_out"] + [fitted]), dict(fold, inner=[])]
        for case in cases:
            with self.assertRaises(ValueError):
                lomo.check_fold("4", case, self.rows, self.crops)
        for a, b in ((fitted, held), (fitted, inner), (inner, held)):
            shared = dict(self.crops)
            shared[b] = shared[a][:32] + shared[b][32:]
            with self.assertRaises(ValueError):
                lomo.check_fold("4", fold, self.rows, shared)
        moved = [dict(r, sequence=self.by_id[fitted]["sequence"]) if r["id"] == held else r for r in self.rows]
        with self.assertRaises(ValueError):
            lomo.check_fold("4", fold, moved, self.crops)

    def test_ball_tracks_carrying_a_number_label_are_ineligible(self):
        ball = next(r for r in self.rows if r["role"] == "ball")
        self.assertEqual(ball["label"], 1)
        self.assertIsNone(lomo.stratum(ball))
        self.assertEqual(lomo.stratum(dict(role="goalkeepers", label=-1)), "unreadable")

    def test_frame_budgets_are_nested_and_match_the_earlier_five_frame_policy(self):
        for n in range(1, 800):
            stored = lomo.uniform_indices(n, 25)
            self.assertEqual(stored, sorted(set(stored)))
            self.assertEqual(len(stored), min(n, 25))
            for arm, name in ((1, "one"), (5, "five")):
                chosen = lomo.uniform_indices(n, arm)
                self.assertEqual(chosen, selected_indices(n, name))
                self.assertLessEqual(set(chosen), set(stored))
        with self.assertRaises(ValueError):
            lomo.uniform_indices(0, 5)

    def test_balanced_draw_is_seeded_and_equalizes_classes(self):
        labels = [1]*900 + [2]*90 + [3]*10
        seeds = [lomo.epoch_seed("s", fold, epoch) for fold in ("4", "6") for epoch in (1, 2)]
        self.assertEqual(len(set(seeds)), 4)
        a = lomo.balanced_draw(labels, 6000, np.random.default_rng(seeds[0]))
        b = lomo.balanced_draw(labels, 6000, np.random.default_rng(seeds[0]))
        np.testing.assert_array_equal(a, b)
        share = np.bincount(np.asarray(labels)[a], minlength=4)[1:]/6000
        np.testing.assert_allclose(share, 1/3, atol=.03)

    def test_squads_follow_number_sets_when_clip_sides_swap(self):
        lomo.assign_teams(self.rows)
        for game in lomo.GAMES:
            low = {r["team"] for r in self.rows if r["game"] == game and 0 < r["label"] < 5 and r["role"] == "player"}
            high = {r["team"] for r in self.rows if r["game"] == game and r["label"] > 9}
            self.assertEqual((len(low), len(high)), (1, 1))
            self.assertNotEqual(low, high)
        self.assertTrue(all(r["team"] is None for r in self.rows if r["role"] == "ball"))
        self.assertTrue(all(r["team"] for r in self.rows if r["label"] == -1))
        overlap = lomo.team_overlap(self.rows)
        self.assertEqual(len(overlap["squads"]), 6)
        self.assertEqual(max(p["jaccard"] for p in overlap["pairs"] if not p["same_match"]), 1.)
        self.assertEqual(max(p["jaccard"] for p in overlap["pairs"] if p["same_match"]), 0.)

    def test_exposure_and_rank_counts_separate_seen_and_unseen_kits(self):
        lomo.assign_teams(self.rows)
        low = {g: next(r["team"] for r in self.rows if r["game"] == g and r["label"] == 1 and r["role"] == "player")
               for g in lomo.GAMES}
        kits = {f"{g}{t}": ("shared" if t == low[g] else f"own{g}") for g in lomo.GAMES for t in "ab"}
        fit = [self.by_id[k] for k in self.folds["4"]["fit"]]
        seen = lomo.exposure(next(r for r in self.rows if r["game"] == "4" and r["label"] == 2), fit, kits)
        new = lomo.exposure(next(r for r in self.rows if r["game"] == "4" and r["label"] > 9), fit, kits)
        self.assertTrue(seen["kit_in_fit"] and seen["number_in_fit"])
        self.assertEqual(new, dict(number_in_fit=False, kit_in_fit=False, kit_number_in_fit=False))
        rows = {"k": dict(label=3, frames=40), "u": dict(label=-1, frames=40), "w": dict(label=7, frames=3)}
        logits = np.zeros((25, 100))
        logits[:, 3] = 4
        logits[12, 3], logits[12, 9] = 0, 9
        wrong = np.zeros((3, 100))
        wrong[:, [1, 2, 5, 7]] = [9, 8, 7, 6]
        scores = {"k": logits, "u": logits, "w": wrong}
        self.assertEqual(lomo.rank_counts(scores, rows, 25, 25), dict(n=2, top1=1, top3=1, top5=2, top10=2))
        self.assertEqual(lomo.rank_counts(scores, rows, 1, 25)["top1"], 0)
        self.assertEqual(lomo.rank_counts(scores, rows, 5, 25, lambda r: r["label"] == 3), dict(n=1, top1=1, top3=1, top5=1, top10=1))

    def test_clip_notes_parse_role_side_and_token(self):
        notes = lomo.clip_notes({"name": "x", "trackletid_3": " player team left;10", "trackletid_7": "ball;1",
                                 "trackletid_9": " goalkeepers team right;y"})
        self.assertEqual(notes[3], dict(role="player", side="left", token="10"))
        self.assertEqual(notes[7], dict(role="ball", side=None, token="1"))
        self.assertEqual(notes[9]["role"], "goalkeepers")

    def test_registered_protocol_is_consistent_with_published_provenance(self):
        cfg = json.loads(lomo.PROTOCOL.read_text())
        public = json.loads(lomo.PROVENANCE.read_text())
        t, e = cfg["training"], cfg["evaluation"]
        self.assertEqual(public["protocol_sha256"], public_hash(cfg))
        self.assertEqual(tuple(cfg["games"]), lomo.GAMES)
        self.assertEqual(set(public["folds"]), set(lomo.GAMES))
        self.assertEqual(len(cfg["initialization"]["sha256"]), 64)
        self.assertTrue(cfg["initialization"]["url"].endswith(cfg["initialization"]["sha256"][:8] + ".pth"))
        self.assertLessEqual(t["epochs"], t["cosine_epochs"])
        h = cfg["historical_recipe"]
        self.assertEqual((t["device"], t["precision"], t["batch"], t["learning_rate"], t["epochs"], t["cosine_epochs"]),
                         (h["device"], h["precision"], h["batch"], h["learning_rate"], h["selected_epoch"], h["cosine_epochs"]))
        self.assertEqual(t["frames_per_tracklet"], h["frames_per_tracklet_per_epoch"])
        self.assertEqual(t["presentations_per_epoch"] % t["batch"], 0)
        mean_pool = sum(fold["fit_frames"] for fold in public["folds"].values())/len(public["folds"])
        self.assertLess(abs(t["presentations_per_epoch"] - mean_pool), t["batch"])
        self.assertGreater(t["data_workers"], 0)
        self.assertAlmostEqual(t["learning_rate"], cfg["historical_recipe"]["learning_rate"]*t["batch"]/cfg["historical_recipe"]["batch"])
        for key in ("weight_decay", "label_smoothing"):
            self.assertEqual(t[key], cfg["historical_recipe"][key])
        self.assertEqual((cfg["model"]["dropout"], cfg["model"]["input_size"], cfg["model"]["classes"]), (.4, [256, 128], 100))
        self.assertEqual(e["frames_per_tracklet"], 25)
        self.assertEqual(e["selection"], "none")
        squads = {name for name in public["squads"]["squads"]}
        self.assertEqual(set(cfg["kits"]), squads)
        self.assertEqual(set(cfg["squad_anchor_numbers"]), squads)
        for game, fold in public["folds"].items():
            self.assertEqual(fold["fit_frames_at_budget"][str(t["frames_per_tracklet"])], fold["fit_frames"])
            self.assertNotIn(game, fold["fit_games"])
            self.assertTrue(all(name.startswith(game) for name in fold["held_out_squads"]))
        self.assertEqual(public["shared_crop_digests"], {"4/6": 0, "4/9": 0, "6/9": 0})

    def test_summary_refuses_incomplete_epoch_logs_and_pools_counts(self):
        from scripts.summarize_jersey_lomo import add, check_log, rate
        self.assertEqual(len(check_log([dict(epoch=e) for e in range(1, 16)], 15)), 15)
        for bad in ([dict(epoch=e) for e in range(1, 15)], [dict(epoch=e) for e in (2, 1) + tuple(range(3, 16))]):
            with self.assertRaises(ValueError):
                check_log(bad, 15)
        total = add(add({}, dict(n=3, top1=1)), dict(n=5, top1=2))
        self.assertEqual((total, rate(total), rate(dict(n=0, top1=0))), (dict(n=8, top1=3), .375, None))

    def test_digit_head_decodes_to_whole_numbers_and_derived_protocol_is_head_only(self):
        try:
            import torch
            from scripts.train_jersey_lomo import make_loss, to_numbers as decode
        except ImportError:
            self.skipTest("torch is unavailable")
        out = torch.full((3, 20), -9.)
        out[0, 4], out[0, 10 + 7] = 9., 9.
        out[1, 0], out[1, 10 + 5] = 9., 9.
        out[2, 0], out[2, 10 + 0] = 9., 9.
        joint = decode(out, "digits")
        self.assertEqual(joint.argmax(1)[:2].tolist(), [47, 5])
        self.assertLess(float(joint[2, 0]), -20)
        self.assertNotEqual(int(joint[2].argmax()), 0)
        self.assertTrue(torch.equal(decode(out, "number"), out))
        loss = make_loss("digits", .1)
        right = loss(out[:2], torch.tensor([47, 5]))
        wrong = loss(out[:2], torch.tensor([74, 50]))
        self.assertLess(float(right), float(wrong))
        parent = json.loads(lomo.PROTOCOL.read_text())
        child = json.loads(json.dumps(parent))
        child.update(id="x", parent_protocol_sha256=public_hash(parent))
        child["model"]["head"] = "digits"
        self.assertTrue(lomo.derived_from_parent(child, parent))
        child["training"]["learning_rate"] = .002
        self.assertFalse(lomo.derived_from_parent(child, parent))
        child["training"]["learning_rate"] = parent["training"]["learning_rate"]
        child["parent_protocol_sha256"] = "0" * 64
        self.assertFalse(lomo.derived_from_parent(child, parent))

    def test_track_rank_matches_rank_counts_and_pairing_is_exhaustive(self):
        from scripts.compare_jersey_heads import paired
        logits = np.zeros((25, 100))
        logits[:, 3] = 4
        row = dict(label=3, frames=40)
        self.assertEqual(lomo.track_rank(logits, row, 5, 25), 1)
        self.assertEqual(lomo.track_rank(logits, dict(label=9, frames=40), 5, 25), 2)
        p = paired([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
        self.assertEqual(p, dict(n=5, whole_number=3, digits=2, both=1, digits_only=1, whole_number_only=2, neither=1))

    def test_colour_protocol_changes_only_the_registered_augmentation(self):
        try:
            from scripts.train_jersey_lomo import transforms_for
        except ImportError:
            self.skipTest("torchvision is unavailable")
        from scripts.compare_jersey_heads import COMPARATOR, paired
        root = json.loads(lomo.PROTOCOL.read_text())
        digits = json.loads(COMPARATOR.read_text())
        colour = json.loads(json.dumps(digits))
        colour.update(id="c", parent_protocol_sha256=public_hash(root), comparator_protocol_sha256=public_hash(digits),
                      augmentation=dict(hue=.5, grayscale_p=.5))
        self.assertTrue(lomo.derived_from_parent(colour, root) and lomo.same_except_identity(colour, digits))
        colour["training"]["epochs"] = 14
        self.assertFalse(lomo.derived_from_parent(colour, root) or lomo.same_except_identity(colour, digits))
        history, robust = (transforms_for(True, [256, 128], c).transforms for c in (None, dict(hue=.5, grayscale_p=.5)))
        self.assertEqual([type(t).__name__ for t in history], [type(t).__name__ for t in robust])
        jitter = [t for t in robust if type(t).__name__ == "ColorJitter"][0]
        gray = [t for t in robust if type(t).__name__ == "RandomGrayscale"][0]
        base = [t for t in history if type(t).__name__ == "ColorJitter"][0]
        self.assertEqual((jitter.hue, gray.p), ((-.5, .5), .5))
        self.assertEqual((jitter.brightness, jitter.contrast, jitter.saturation), (base.brightness, base.contrast, base.saturation))
        self.assertEqual(paired([1, 0], [0, 0], ("a", "b"))["a_only"], 1)

    def test_fitting_transform_keeps_the_historical_order(self):
        try:
            from scripts.train_jersey_lomo import transforms_for
        except ImportError:
            self.skipTest("torchvision is unavailable")
        names = [type(t).__name__ for t in transforms_for(True, [256, 128]).transforms]
        self.assertEqual(names, ["Resize", "RandomAffine", "RandomPerspective", "ColorJitter", "RandomGrayscale",
                                 "GaussianBlur", "ToTensor", "Normalize", "RandomErasing"])
        self.assertEqual([type(t).__name__ for t in transforms_for(False, [256, 128]).transforms],
                         ["Resize", "ToTensor", "Normalize"])

    def test_fitting_dataset_survives_pickling_for_loader_workers(self):
        try:
            from scripts.train_jersey_lomo import Crops, Draw
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("torchvision is unavailable")
        import io
        import pickle
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (40, 90), "red").save(stream, "JPEG")
        data = pickle.loads(pickle.dumps(Crops([(stream.getvalue(), 7)]*3, [256, 128])))
        image, label = data[2]
        self.assertEqual((tuple(image.shape), label, len(data)), ((3, 256, 128), 7, 3))
        draw = Draw()
        self.assertEqual(len(draw), 0)
        draw.indices = [2, 0]
        self.assertEqual((list(draw), len(draw)), ([2, 0], 2))


if __name__ == "__main__":
    unittest.main()
