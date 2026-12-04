import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_tracking import audit_sequences, read_boxes, verify_counts


class TrackingAuditTest(unittest.TestCase):
    def test_geometry_counts_coincident_boxes_and_ignores_identity(self):
        with TemporaryDirectory() as tmp:
            seq = Path(tmp) / "SNMOT-060"
            (seq / "gt").mkdir(parents=True)
            (seq / "det").mkdir()
            (seq / "gameinfo.ini").write_text("[Sequence]\ngameID=4\n")
            (seq / "gt/gt.txt").write_text("1,1,2,3,4,5,1\n1,2,2,3,4,5,1\n")
            (seq / "det/det.txt").write_text("1,-1,2,3,4,5,1\n")
            row, = audit_sequences(Path(tmp), [seq.name])
            self.assertEqual((row["gt_boxes"], row["det_boxes"], row["exact_frame_box_matches"]), (2, 1, 1))
            self.assertTrue(row["all_detection_ids_anonymous"] and row["all_confidences_one"])
            for wrong in ([], [seq.name, seq.name], ["SNMOT-061"]):
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    audit_sequences(Path(tmp), wrong)
            (seq / "det/det.txt").write_text("1,-1,2,nan,4,5,1\n")
            with self.assertRaises(ValueError):
                read_boxes(seq / "det/det.txt")

    def test_historical_scalars_are_percentages(self):
        row = dict(CLR_TP=90, CLR_FN=10, CLR_FP=3, IDSW=2, IDTP=80,
                   IDFP=20, IDFN=20, MOTA=85, IDF1=80)
        self.assertEqual(verify_counts(row)["gt_boxes"], 100)
        with self.assertRaises(ValueError):
            verify_counts(row | {"MOTA": .85})

    def test_public_split_and_geometry_support_the_report(self):
        root = Path(__file__).resolve().parents[1] / "results/tracking-audit-001"
        with (root / "sequence-audit.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({r["sequence"] for r in rows}), 57)
        splits = {}
        for row in rows:
            splits.setdefault(row["reid_default_split"], []).append(row["game"])
            self.assertEqual(row["det_boxes"], row["gt_boxes"])
            self.assertEqual(row["det_boxes"], row["exact_frame_box_matches"])
            self.assertEqual(row["all_detection_ids_anonymous"], "True")
            self.assertEqual(row["all_confidences_one"], "True")
        self.assertEqual(sum(int(row["det_boxes"]) for row in rows), 733002)
        self.assertEqual((len(splits["train"]), len(splits["query_gallery"])), (47, 10))
        self.assertEqual(set(splits["train"]) & set(splits["query_gallery"]), {"4", "6", "9"})
