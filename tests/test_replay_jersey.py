import unittest
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.replay_jersey import FRAME_FIELDS, budget_frames, plurality, recover_prefix, sha, split_ids
from scripts.audit_jersey_split import cross_split_duplicates
from scripts.analyze_jersey_votes import class_report, reliability, stable_from


class TestJerseyProtocol(unittest.TestCase):
    def test_published_readback_matches_full_replay_and_paired_denominators(self):
        root = Path(__file__).resolve().parents[1] / "results/jersey-validation-001"
        source = root / "replay.json"
        run = json.loads(source.read_text())
        readback = json.loads((root / "vote-analysis.json").read_text())
        self.assertEqual(sha(source), readback["replay_summary_sha256"])
        self.assertEqual(run["private_frame_csv_sha256"], readback["frame_sha256"])
        self.assertEqual(run["reused_frame_scores"] + run["newly_scored_frames"], readback["frames"])
        self.assertEqual(run["available_validation_frames"], readback["frames"])
        self.assertEqual(sum(r["support"] for r in readback["frame_report"]["classes"]), readback["frames"])
        paired = readback["five_vs_full"]
        self.assertEqual(sum(paired.values()), readback["tracklets"])
        totals = {r["budget"]:r["correct"] for r in run["results"] if r["threshold"] == 0}
        self.assertEqual(totals["5"], paired["both_correct"] + paired["five_only"])
        self.assertEqual(totals["full"], paired["both_correct"] + paired["full_only"])
        self.assertTrue(readback["historical_readback"]["same_error_ids_labels_predictions_and_sizes"])

    def test_prefix_stability_uses_first_observation_to_break_ties(self):
        self.assertEqual(stable_from([1, 2, 2, 1, 2]), (2, 5))

    def test_calibration_boundaries_and_unpredicted_classes(self):
        bins = reliability([(0., False), (.1, True), (1., True)])
        self.assertEqual([r["count"] for r in bins["bins"]], [1,1,0,0,0,0,0,0,0,1])
        self.assertAlmostEqual(bins["ece"], .3)
        report = class_report([(1,1),(2,1)])
        self.assertIsNone(report["classes"][1]["precision"])
        self.assertEqual(report["classes"][1]["recall"], 0)
        self.assertAlmostEqual(report["macro_f1"], 1/3)

    def test_resume_validates_content_order_labels_and_scores(self):
        frames = ["train/images/1/1_1.jpg", "train/images/1/1_2.jpg"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "frames.csv"
            def write(rows):
                path.write_text(",".join(FRAME_FIELDS) + "\n" + rows, encoding="utf-8")
                return sha(path)

            digest = write(f"{frames[0]},7,8,0.75\n")
            self.assertEqual(recover_prefix(path, digest, frames, {"1":7}, 100), {frames[0]:(8, .75)})
            with self.assertRaises(ValueError):
                recover_prefix(path, "0"*64, frames, {"1":7}, 100)
            for bad in [f"{frames[1]},7,8,0.75\n", f"{frames[0]},6,8,0.75\n",
                        f"{frames[0]},7,100,0.75\n", f"{frames[0]},7,8,nan\n",
                        (f"{frames[0]},7,8,0.75\n")*2]:
                with self.subTest(row=bad), self.assertRaises(ValueError):
                    recover_prefix(path, write(bad), frames, {"1":7}, 100)

    def test_exact_duplicate_across_tracklets_and_excluded_unknown(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            for pid, contents in [("1",b"a"), ("2",b"a"), ("3",b"b")]:
                archive.writestr(f"train/images/{pid}/{pid}_1.jpg", contents)
            got = cross_split_duplicates(archive, {"1":"train","2":"validation"})
        self.assertEqual(got["shared_jpeg_hashes"], 1)
        self.assertEqual(got["matching_files"], {"train":1,"validation":1})
        self.assertEqual(got["crops_scanned"], {"train":1,"validation":1})

    def test_holdout_only_known_and_order_invariant(self):
        gt = {str(i): (i % 99)+1 for i in range(100)}
        gt["105"] = -1
        val = split_ids(gt)
        self.assertEqual(val, split_ids(dict(reversed(list(gt.items())))))
        self.assertEqual(len(set(val)), 15)
        self.assertNotIn("105", val)

    def test_budgets_use_numeric_time_without_duplicating_short_tracks(self):
        frames = ["1_10.jpg","1_2.jpg","1_13.jpg"]
        self.assertEqual(budget_frames(frames,1), ["1_10.jpg"])
        self.assertEqual(budget_frames(frames,2), ["1_2.jpg","1_13.jpg"])
        self.assertEqual(len(set(budget_frames(frames,5))), 3)

    def test_confidence_cutoff_inclusive_and_ties_follow_first_observation(self):
        self.assertEqual(plurality([(6,.7),(7,.8),(7,.3)],.7), (6,2))
        self.assertEqual(plurality([(7,.3)],.7), (-1,0))
