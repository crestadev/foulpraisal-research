import unittest
import io
from zipfile import ZipFile

from scripts.replay_jersey import budget_frames, plurality, split_ids
from scripts.audit_jersey_split import cross_split_duplicates


class TestJerseyProtocol(unittest.TestCase):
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
