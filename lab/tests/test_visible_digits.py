"""Visible shirt reading must remain separate from the track and research decisions."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.api.jobs import pipeline_config
from service.jersey import visible
from service.pipeline import export, run


class VisualRules(unittest.TestCase):
    def result(self, numbers, fps=25):
        votes = [dict(number=n, frame=i) for i, n in enumerate(numbers) if n]
        return visible.decide(votes, np.arange(len(numbers))/fps)

    def test_requires_multiple_moments_and_rejects_isolated_outliers(self):
        self.assertEqual(self.result([])["reason"], "too_few_matches")
        self.assertEqual(self.result([41]*7)["reason"], "too_few_matches")
        self.assertEqual(self.result([41]*8)["reason"], "single_burst")
        self.assertEqual(self.result([41]*8 + [None]*30 + [41])["reason"], "single_burst")
        self.assertEqual(self.result([41]*4 + [None]*30 + [41]*4, 60)["reason"], "single_burst")
        good = self.result([41]*4 + [None]*30 + [41]*4)
        self.assertEqual(good["number"], 41)
        self.assertEqual(good["evidence_frames"], [0, 1, 2, 3, 34, 35, 36, 37])

    def test_competing_votes_do_not_get_a_number(self):
        for others in [[11]*5, [11]*8, [11, 15]*4]:
            result = self.result([42]*4 + [None]*30 + [42]*4 + others)
            self.assertIsNone(result["number"])
            self.assertEqual(result["reason"], "competing_numbers")

    def test_conflict_is_scoped_to_simultaneous_teammates(self):
        readings = {t: self.result([27]*8, fps=4) for t in range(4)}
        people = {i: dict(team=1 if i != 2 else 2, frames=range(30) if i != 3 else range(30, 50)) for i in readings}
        visible.suppress_conflicts(readings, people)
        players = {str(i): dict(jersey_advisory=r) for i, r in readings.items()}
        self.assertEqual(export._shirt_suggestions(dict(players=players)), {2: "~27", 3: "~27"})
        for i in (0, 1):
            self.assertEqual(readings[i]["reason"], "team_conflict")
            self.assertFalse(readings[i]["evidence_frames"])

    def test_classifier_mode_is_unchanged_without_explicit_request(self):
        self.assertFalse(pipeline_config({"jersey": {"recipe": "historical"}}).visible_digits)
        self.assertFalse(pipeline_config({"visible_digits": True}).visible_digits)
        self.assertTrue(pipeline_config({"jersey": {"recipe": "historical"}, "visible_digits": True}).visible_digits)
        with patch.object(visible, "FONT", Path("does-not-exist.ttf")):
            self.assertFalse(visible.available())
            with self.assertRaises(ValueError):
                visible.VisibleDigits({}, [], .4)

    def test_dark_featureless_and_tiny_crops_abstain(self):
        for image in (np.full((120, 68, 3), 240, np.uint8), np.zeros((100, 46, 3), np.uint8),
                      np.zeros((10, 5, 3), np.uint8)):
            self.assertIsNone(visible._patch(image))

    def test_pair_needs_repeated_clear_wins_over_single_digits(self):
        votes = [dict(frame=i*5, number=37, single_margin=.02 if i < 7 else -.04) for i in range(10)]
        times = np.arange(100)/25
        self.assertIsNone(visible._pair_decision(votes, times)["number"])
        votes[7]["single_margin"] = .02
        self.assertEqual(visible._pair_decision(votes, times)["number"], 37)
        extra = [dict(frame=i*5, number=37, single_margin=0) for i in range(10, 16)]
        self.assertIsNone(visible._pair_decision(votes + extra, times)["number"])
        self.assertEqual(visible._pair_decision(votes, times/5)["reason"], "single_burst")

    def test_consistent_single_glyph_can_veto_but_never_replace_a_pair(self):
        votes = [dict(frame=i*5, number=49, single_alternative=9) for i in range(8)]
        times = np.arange(40)/25
        result = visible._whole_decision(votes, times)
        self.assertEqual(result["reason"], "competing_numbers")
        self.assertIsNone(result["number"])
        self.assertFalse(result["evidence_frames"])
        votes[-1].pop("single_alternative")
        self.assertEqual(visible._whole_decision(votes, times)["number"], 49)

    def test_both_halves_need_distinct_strokes(self):
        ink = np.zeros((20, 20), np.float32)
        ink[:, 2:6] = 1
        ink[:7, 13:17] = 1
        self.assertFalse(visible._separated(ink))
        ink[:, 13:17] = 1
        self.assertTrue(visible._separated(ink))
        self.assertFalse(visible._separated(np.ones_like(ink)))


@unittest.skipUnless(visible.available(), "No local Impact font")
class VisibleImages(unittest.TestCase):
    def test_missing_second_font_keeps_original_path(self):
        with patch.object(visible, "SECOND_FONT", Path("missing-secondary.ttf")):
            reader = visible.VisibleDigits({1: dict(team=1)}, np.arange(40)/25, .4)
            self.assertIsNone(reader.pair_bank)
            reader.votes[1] = [dict(frame=i*5, number=22) for i in range(8)]
            records = {"1": {}}
            self.assertFalse(reader.finish(records)["pair_fallback"])
            self.assertEqual(records["1"]["visible_digits"]["number"], 22)

    def test_passes_cannot_pool_votes_or_override_a_contested_reading(self):
        reader = visible.VisibleDigits({i: dict(team=1, frames=range(80)) for i in range(1, 5)}, np.arange(80)/25, .4)
        reader.pair_bank = (None, None, "test")
        strong = [dict(frame=i*5, number=32, single_margin=.02) for i in range(8)]
        reader.votes[1], reader.pair_votes[1] = strong[:4], strong[4:]
        reader.votes[2] = strong + [dict(frame=40+i, number=17) for i in range(8)]
        reader.pair_votes[2] = strong
        reader.votes[3], reader.pair_votes[4] = strong, strong
        records = {str(i): {} for i in reader.people}
        reader.finish(records)
        self.assertEqual(records["1"]["visible_digits"]["reason"], "too_few_matches")
        self.assertEqual(records["2"]["visible_digits"]["reason"], "competing_numbers")
        for tid in ("3", "4"):
            result = records[tid]["visible_digits"]
            self.assertEqual(result["reason"], "team_conflict")
            self.assertIsNone(result["number"])

    @staticmethod
    def small_print(number, path, blur):
        image = Image.new("RGB", (96, 200), "white")
        font = ImageFont.truetype(str(path), 36)
        ImageDraw.Draw(image).text((48, 60), str(number), fill=(12, 14, 16), font=font, anchor="mm")
        soft = cv2.GaussianBlur(np.asarray(image), (0, 0), blur)
        return cv2.resize(soft, (43, 94), interpolation=cv2.INTER_AREA)

    @unittest.skipUnless(visible.SECOND_FONT.is_file(), "No local Bahnschrift font")
    def test_small_print_and_single_digit_controls(self):
        for num in (*range(1, 10), 13, 27, 74):
            with self.subTest(number=num):
                reader = visible.VisibleDigits({1: dict(team=1)}, np.arange(80)/25, .4)
                font = visible.SECOND_FONT if num >= 10 else visible.FONT
                for i in range(14):
                    crop = self.small_print(num, font, 1.1+i*.1)
                    reader.observe(1, i*5, crop, .95, False)
                records = {"1": {}}
                reader.finish(records)
                active = records["1"]["visible_digits"]
                if num < 10:
                    self.assertIn(active["number"], (None, num))
                else:
                    self.assertEqual(active["number"], num)
                    self.assertEqual(active["matcher"], "separated_pair")
                    self.assertGreaterEqual(active["clear_support"], 8)
                    self.assertEqual(len(set(active["evidence_frames"])), active["support"])

    @unittest.skipUnless(visible.SECOND_FONT.is_file(), "No local Bahnschrift font")
    def test_pair_variants_and_repeated_frames_count_once(self):
        reader = visible.VisibleDigits({1: dict(team=1)}, np.arange(80)/25, .4)
        crop = self.small_print(27, visible.SECOND_FONT, 1.5)
        for i in range(12):
            reader.observe(1, i*5, crop, .9, False)
            reader.observe(1, i*5, self.small_print(27, visible.SECOND_FONT, 1.1+i*.1), .9, False)
        self.assertEqual(len(reader.pair_votes[1]), 1)
        result = {"1": {}}
        reader.finish(result)
        self.assertIsNone(result["1"]["visible_digits"]["number"])

    def test_known_shapes_and_duplicate_frames(self):
        for num in (5, 26, 51, 77):
            img = Image.new("RGB", (96, 200), "white")
            font = ImageFont.truetype(str(visible.FONT), 36)
            ImageDraw.Draw(img).text((48, 60), str(num), fill="black", font=font, anchor="mm")
            crop = np.asarray(img)
            self.assertEqual(visible.match(visible._patch(crop))[0], num)
        reader = visible.VisibleDigits({1: dict(team=1)}, np.arange(14), .4)
        reader.observe(1, 0, crop, .3, False)
        reader.observe(1, 1, crop, .95, True)
        self.assertEqual(reader.examined[1], 0)
        for index in range(2, 14):
            reader.observe(1, index, crop, .95, False)
        result = {"1": {}}
        reader.finish(result)
        saved = result["1"]["visible_digits"]
        self.assertEqual(saved["votes"], 1)
        self.assertIsNone(saved["number"])

    def test_visual_pass_preserves_registered_arms_reanalysis_and_exports(self):
        from test_pipeline import Scene, execute
        from service.pipeline.stages import ScriptedEmbedder
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"out"
            scene = Scene(folder, frames=30, seed=7)
            config = run.PipelineConfig(visible_digits=True, annotate=False)
            execute(scene, out, None, jersey=True, config=config, embedder=ScriptedEmbedder())
            raw = json.loads((out/"raw/jersey.json").read_text())
            self.assertTrue(raw["visible_digits"]["experimental"])
            before = json.loads((out/"report.json").read_text())
            after = run.reanalyse(out, {}, config)
            self.assertEqual(after["jersey"]["advisory_budget"], "visible_digits")
            for tid, track in raw["tracks"].items():
                self.assertEqual(set(track["arms"]), {"1", "5", "25"})
                player = after["players"][tid]
                self.assertEqual(player["jersey_reference"]["status"], track["arms"]["5"]["status"])
                self.assertEqual(before["players"][tid]["jersey_advisory"], player["jersey_advisory"])
                self.assertIsNone(player["jersey_advisory"]["number"])
            with (out/"jersey_advisory.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 4*len(raw["tracks"]))
                self.assertTrue(all(None not in r and None not in r.values() for r in rows))
