import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline.stages import ByteTrackAssociator, GOALKEEPER, PLAYER, REFEREE
from service.pipeline.tracking import RoleVotes


def observe(tracker, role, *, shirt=(100, 135), feature=(1., 0.), x=40, score=.9, shot=0):
    return tracker.update([[x, 50, x+20, 110]], [score],
                          np.array([feature], np.float32) if score >= .4 and feature else None,
                          [role], [score >= .4], {"segment": shot}, shirts=[shirt])


def established(role=PLAYER, **kwargs):
    tracker = ByteTrackAssociator(25, **kwargs)
    for _ in range(6):
        observe(tracker, role)
    return tracker


class RoleContinuity(unittest.TestCase):
    def test_isolated_label_changes_retain_identity_in_both_directions(self):
        for role, conflict in [(PLAYER, REFEREE), (REFEREE, PLAYER)]:
            t = established(role)
            for label in [conflict, role, conflict, conflict, role]:
                item, = observe(t, label, x=41)
                self.assertEqual((item["track_id"], item["detection"]), (1, 0))

    def test_require_recent_spatial_and_appearance_evidence(self):
        for change in [dict(x=48), dict(shirt=None), dict(feature=None), dict(feature=(0., 1.)),
                       dict(shirt=(160, 135)), dict(feature=(.68, .73))]:
            with self.subTest(change=change):
                t = established()
                self.assertEqual(observe(t, REFEREE, **change), [])
        self.assertEqual(observe(established(w_app=0), REFEREE), [])
        self.assertEqual(observe(established(GOALKEEPER), REFEREE), [])
        t = established()
        for _ in range(3):
            t.update([], [], None, [], [], {"segment": 0})
        self.assertEqual(observe(t, REFEREE), [])
        self.assertNotEqual(observe(established(), REFEREE, shot=1)[0]["track_id"], 1)

    def test_no_handoff_when_another_track_or_box_is_close(self):
        t = established()
        result = t.update([[40, 50, 60, 110], [48, 50, 68, 110]], [.9, .9], np.ones((2, 2)),
                          [REFEREE, REFEREE], [True, True], {"segment": 0}, shirts=[[100, 135]]*2)
        self.assertEqual(result, [])
        t = ByteTrackAssociator(25)
        for _ in range(6):
            t.update([[40, 50, 60, 110], [48, 50, 68, 110]], [.9, .9], np.ones((2, 2)),
                     [PLAYER, PLAYER], [True, True], {"segment": 0}, shirts=[[100, 135]]*2)
        self.assertEqual(observe(t, REFEREE, feature=(1., 1.)), [])

    def test_weak_labels_cannot_change_history_or_extend_the_budget(self):
        t = established(REFEREE)
        strong_frame = t.tracks[0].last_strong
        for _ in range(t.weak_limit):
            item, = observe(t, PLAYER, score=.25)
            self.assertEqual((item["track_id"], item["association"]), (1, "recovered"))
            self.assertEqual((t.tracks[0].role, t.tracks[0].last_strong), (REFEREE, strong_frame))
        self.assertEqual(observe(t, PLAYER, score=.25), [])


class TrackRole(unittest.TestCase):
    def test_repeated_referee_evidence_survives_long_player_stretches(self):
        for fps in (25, 30):
            votes = RoleVotes(fps)
            for i in range(5*fps):
                votes.observe(i, "referee" if i // fps in (0, 4) else "player", True)
            self.assertEqual(votes.resolve(), ("referee", "repeated_referee_support"))

    def test_short_burst_sparse_conflicts_or_weak_labels_cannot_demote_players(self):
        for refs in (range(25), range(0, 100, 6), [1, 2]):
            votes = RoleVotes(25)
            for i in range(64):
                votes.observe(i, "referee" if i in refs else "player", True)
            for i in range(64, 160):
                votes.observe(i, "referee", False)
            self.assertEqual(votes.resolve()[0], "player")
        keeper = RoleVotes(25)
        for i in range(100):
            keeper.observe(i, "goalkeeper" if 20 <= i < 80 else "referee", True)
        self.assertEqual(keeper.resolve()[0], "goalkeeper")

    def test_strong_referee_majority_ignores_weak_player_recovery(self):
        votes = RoleVotes(25)
        for i in range(12):
            votes.observe(i, "referee" if i < 5 else "player", i < 5)
        self.assertEqual(votes.resolve(), ("referee", "primary_majority"))
