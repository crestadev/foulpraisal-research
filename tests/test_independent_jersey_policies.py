import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scripts.build_jersey_cohort import PROTOCOL
from scripts.measure_jersey_budgets import can_stop, decisions, expected_jobs, measure_request, selected_indices
from scripts.score_jersey_study import lower_delta, lower_successes, read_requests, weighted_accuracy

CFG=json.loads(PROTOCOL.read_text())


def probabilities(p, label=8, n=1):
    v=np.full((n,100),(1-p)/99,dtype=np.float64)
    v[:,label]=p
    return v


class JerseyIndependentPolicies(unittest.TestCase):
    def test_policies_share_short_tracks_and_sample_endpoints(self):
        for name in ("five","full","prefix5","early5"):
            self.assertEqual(selected_indices(3,name),[0,1,2])
        self.assertEqual(selected_indices(10,"five"),[0,2,4,6,9])
        self.assertEqual(selected_indices(10,"one"),[4])
        self.assertEqual(selected_indices(10,"prefix5"),list(range(5)))

    def test_unknown_abstention_invalid_zero_and_numeric_decisions(self):
        for p,label,expected in [(.34,6,-1),(.35,6,None),(.599,6,None),(.60,6,6),(.99,0,None)]:
            answer=decisions(probabilities(p,label),CFG["decisions"])
            self.assertEqual(answer,{"mean":expected,"plurality":expected})

    def test_early_arm_pays_for_exactly_the_prefix_it_reads(self):
        calls=[]
        def forward(batch):
            calls.extend(row[0] for row in batch)
            return probabilities(.98,9,len(batch)),0.
        items=[(k,None) for k in [1,3,5,7,9,12]]
        row,_=measure_request(items,"early5",CFG,forward,25)
        self.assertEqual(calls,[1,3,5])
        self.assertEqual((row["reads"],row["batches"],row["observation_wait_s"]),(3,3,4/25))
        self.assertFalse(can_stop(probabilities(.95,0,4),CFG["decisions"]))
        self.assertFalse(can_stop(probabilities(.8,9,4),CFG["decisions"]))
        self.assertEqual(measure_request(items,"prefix5",CFG,forward,25)[0]["batches"],5)

    def test_census_and_nonzero_uncertainty_with_zero_sampled_discordance(self):
        cells=[dict(game="a",N=10,n=10,gain=3,loss=1),dict(game="b",N=4,n=4,gain=0,loss=1)]
        self.assertAlmostEqual(lower_delta(cells,.05),(.2-.25)/2)
        self.assertLess(lower_delta([dict(game="a",N=100,n=10,gain=0,loss=0)],.05),0.)
        self.assertEqual(lower_successes(10,4,0,.05),0)

    def test_coverage_counts_unknown_and_scores_abstentions_as_errors(self):
        r=weighted_accuracy(["a","b","c"],{"a":.2,"b":.2,"c":.6},{"a":8,"b":8,"c":-1},{"a":8,"b":None,"c":-1})
        self.assertAlmostEqual(r["accuracy"],.8)
        self.assertAlmostEqual(r["coverage"],.8)
        self.assertEqual(r["known_numeric_coverage"],.5)
        self.assertEqual(r["unreadable_recall"],1.)

    def test_missing_repetition_blocks_unblinding(self):
        roster=[dict(id="0",timing_panel=True)]
        self.assertEqual(len(expected_jobs(roster,CFG)),15)
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"measurements.sqlite"
            with closing(sqlite3.connect(f)) as db, db:
                db.execute("CREATE TABLE requests(track TEXT,arm TEXT,rep INTEGER)")
                db.execute("INSERT INTO requests VALUES ('0','one',0)")
            with self.assertRaisesRegex(ValueError,"Incomplete paired coverage"):
                read_requests(f,roster,CFG,{})
