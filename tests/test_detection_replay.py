import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.replay_detection import inventory, size_recall


class DetectionReplayTests(unittest.TestCase):
    def test_byte_identity_is_distinct_from_shared_filename_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, split in enumerate(("train", "valid", "test")):
                folder = root / split
                (folder/"images").mkdir(parents=True)
                (folder/"labels").mkdir()
                stem = f"same_{i}.rf.export"
                (folder/"images"/(stem+".jpg")).write_bytes(bytes([i]))
                (folder/"labels"/(stem+".txt")).write_text("2 .5 .5 .2 .2")
            pair = inventory(root)["pairwise_intersections"]["train/valid"]
            self.assertEqual(pair, dict(image_sha256=0, pre_export_stem=0, filename_prefix=1))

    def test_size_recall_prevents_double_matches_and_class_substitution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"labels").mkdir()
            im = root/"sample.jpg"
            Image.new("RGB", (100, 100)).save(im)
            (root/"labels/sample.txt").write_text("0 .5 .5 .1 .1\n2 .5 .5 .5 .5\n")
            boxes = [[45,45,55,55,.9,0], [45,45,55,55,.7,0],
                     [25,25,75,75,.95,3], [25,25,75,75,.1,2]]
            counts = size_recall([(im, boxes)], root)
            self.assertEqual(counts["ball"]["small"], [1, 1])
            self.assertEqual(counts["player"]["larger"], [0, 1])
