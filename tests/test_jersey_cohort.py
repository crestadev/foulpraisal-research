import json
from pathlib import Path
import unittest

from scripts.build_jersey_cohort import PROTOCOL, order, public_hash, resolve
from scripts.index_jersey_archive import signature


class IndependentCohortTests(unittest.TestCase):
    def test_temporal_signature_and_ambiguous_links(self):
        a = [(1,21,32),(5,25,37)]
        self.assertEqual(signature(a), signature(reversed(a)))
        self.assertNotEqual(signature(a), signature([(1,25,37),(5,21,32)]))
        row = {"split":"train"}
        for bad in ([],[row,row],[{"split":"test"}]):
            with self.assertRaises(ValueError):
                resolve("geometry","train",{"geometry":bad})

    def test_lock_reconciles_declared_partitions_and_strata(self):
        c = json.loads(PROTOCOL.read_text())
        a = json.loads((PROTOCOL.parent/"cohort.json").read_text())
        self.assertEqual(public_hash(c),a["protocol_content_sha256"])
        games = a["matches"]
        pooled = sum(games.values(),[])
        self.assertEqual(len(pooled),len(set(pooled)))
        self.assertEqual(games["development"],sorted(games["evaluation"]+games["development"],
                         key=lambda g:order(c["split_seed"],"game",g))[:1])
        self.assertTrue(all(v==0 for v in a["shared_distinct_crop_hashes"].values()))
        self.assertEqual(a["evaluation_tracklets"],sum(r["enrolled"] for r in a["strata"]))
        self.assertEqual(a["timing_panel"],24)
