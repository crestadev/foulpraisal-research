import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline.stages import ByteTrackAssociator, GOALKEEPER, PLAYER, REFEREE
from service.pipeline.camera import CameraMotion
from service.pipeline.role_support import RoleEndpoints, referee_support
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
        result = t.update([[40, 50, 60, 110], [48, 50, 68, 110]], [.9, .9], np.float32([[1, 0]]*2),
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


class OfficialFragments(unittest.TestCase):
    def setUp(self):
        n = 250
        self.camera = CameraMotion(np.c_[np.arange(n), np.zeros(n)], ["ok"]*n, [None]*n,
                                   np.zeros(n, int), np.ones(n), np.ones(n), np.zeros(n))
        self.ends, self.votes = {}, {}
        self.add(1, 0, 20, "referee")
        self.add(2, 66, 84, "player")
        self.add(3, 110, 130, "referee")

    def add(self, tid, start, stop, label, dx=0, colour=(110, 122), feature=(1., 0.)):
        self.ends[tid], self.votes[tid] = RoleEndpoints(), RoleVotes(25)
        for f in range(start, stop):
            self.votes[tid].observe(f, label, True)
            x = 60 + f + dx
            self.ends[tid].observe(f, [x, 30, x+14, 70], np.asarray(feature), colour)

    def resolve(self):
        return referee_support(self.ends, self.votes, self.camera, 25, .5)

    def test_two_official_fragments_support_a_role_without_joining_tracks(self):
        self.assertEqual(self.resolve(), {2: [1, 3]})
        self.assertEqual(self.ends[2].start[0], 66)
        self.assertEqual(self.ends[2].end[0], 83)
        self.assertEqual(self.votes[2].primary, {"player": 18})
        self.add(3, 110, 130, "player")
        self.assertEqual(self.resolve(), {})

    def test_reject_ambiguous_returns_across_a_pan(self):
        self.add(4, 68, 82, "player", dx=2)
        self.assertEqual(self.resolve(), {})

    def test_no_support_across_a_cut_camera_loss_or_long_absence(self):
        self.camera.state[50] = "unknown"
        self.assertEqual(self.resolve(), {})
        self.camera.state[50] = "ok"
        self.camera.segment[100:] = 1
        self.assertEqual(self.resolve(), {})
        self.camera.segment[100:] = 0
        self.add(3, 190, 210, "referee")
        self.assertEqual(self.resolve(), {})

    def test_reject_conflicting_position_appearance_and_goalkeeper_votes(self):
        for change in [dict(dx=25), dict(colour=(135, 120)), dict(feature=(.6, .8)), dict(colour=None)]:
            self.add(2, 66, 84, "player", **change)
            self.assertEqual(self.resolve(), {})
        self.add(2, 66, 84, "goalkeeper")
        self.assertEqual(self.resolve(), {})

    def test_brief_referee_votes_do_not_override_a_player(self):
        self.add(1, 0, 4, "referee")
        self.add(3, 110, 113, "referee")
        self.assertEqual(self.resolve(), {})
