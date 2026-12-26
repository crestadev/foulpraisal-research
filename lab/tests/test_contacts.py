"""Crowd resolution must add detector observations with evidence for existing identities."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import stages as st
from service.pipeline.contacts import ContactResolver
from service.pipeline.export import _display_people
from service.pipeline.tracking import shirt_chroma
from compare_tracking import contact_window


class Contacts(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((384, 640, 3), np.uint8)
        self.boxes = [[284, 142, 318, 242], [322, 142, 356, 242]]
        self.appearance = np.eye(2, dtype=np.float32)
        self.active = []
        for i, (box, colour) in enumerate(zip(self.boxes, [(40, 200, 90), (230, 230, 230)])):
            x, y, r, b = box
            patch = self.frame[y:b, x:r]
            patch[:] = colour
            self.active.append(SimpleNamespace(track_id=4+i, tlbr=np.array(box), role=st.PLAYER, is_activated=True,
                                               smooth_feat=self.appearance[i], shirts=[shirt_chroma(patch)] * 5))
        self.conf = [.81, .76]
        self.roles = [st.PLAYER, st.PLAYER]

        def detect(image):
            self.assertEqual(image.shape[:2], (192, 320))
            # Reverse detector order. Tracking must use the identity evidence.
            return st.Detections((np.float32(self.boxes) - [160, 96, 160, 96])[::-1],
                                 np.float32(self.conf[::-1]), np.array(self.roles[::-1]))

        self.features = self.appearance.copy()
        self.resolver = ContactResolver(SimpleNamespace(detect=detect),
                                        SimpleNamespace(embed=lambda image, boxes: self.features), .4, .5)

    def row(self, frame, segment=0):
        anchor = [284, 142, 356, 242]
        return dict(frame=frame, camera=dict(segment=segment), detections=[dict(xyxy=anchor)],
                    tracks=[dict(track_id=4, xyxy=anchor, detection_index=0)],
                    shared_boxes=[dict(candidates=[4, 5], detection_index=0, withheld=False)])

    def submit(self, i, segment=0):
        row = self.row(i, segment)
        return self.resolver.advance(row, self.resolver.proposals(row, self.frame, self.active))

    def test_two_frames_recover_two_real_boxes_and_preserve_original_associations(self):
        self.assertIsNone(self.submit(0))
        for row in (self.submit(1), self.resolver.advance()):
            self.assertEqual(row["detections"], self.row(0)["detections"])
            self.assertEqual(row["contact_splits"][0]["original_tracks"], self.row(0)["tracks"])
            self.assertEqual(row["contact_splits"][0]["original_shared"], self.row(0)["shared_boxes"])
            self.assertEqual(row["shared_boxes"], [])
            shown = _display_people(row, [])
            self.assertEqual([t["track_id"] for t in shown], [4, 5])
            self.assertEqual([t["xyxy"] for t in shown], self.boxes)
            self.assertEqual([t["conf"] for t in shown], self.conf)
            self.assertTrue(all(t["association"] == "contact" and not t.get("estimated") for t in shown))
        self.assertEqual(self.resolver.stats["added_observations"], 2)

    def test_no_single_frame_recovery_across_cuts_or_gaps(self):
        self.submit(0)
        self.assertEqual(self.submit(1, 1), self.row(0))
        self.assertEqual(self.submit(3, 1), self.row(1, 1))
        self.assertEqual(self.resolver.advance(), self.row(3, 1))
        self.assertEqual(self.resolver.stats["retries"], 0)

    def test_contact_window_counts_gaps_and_keeps_shared_observations_separate(self):
        self.submit(0)
        rows = [self.submit(1), self.resolver.advance(), self.row(2)]
        rows[1]["shared_boxes"] = self.row(1)["shared_boxes"]
        result = contact_window(rows, 0, 2, 4, 5)
        self.assertEqual(result["observations"], 5)
        self.assertEqual(result["all_present"], 2)
        self.assertEqual(result["all_separate"], 1)
        self.assertEqual(result["missing"], {2: [5]})
        with self.assertRaises(ValueError):
            contact_window(rows, 0, 3, 4, 5)
        with self.assertRaises(ValueError):
            contact_window(rows, 0, 2, 4, 4)

    def test_lost_pair_needs_real_hits_at_the_retry_scale(self):
        self.submit(0)

        def wider(image):
            if image.shape[0] == 192:
                return st.Detections.empty()
            self.assertEqual(image.shape[:2], (256, 426))
            return st.Detections(np.float32(self.boxes) - [107, 64, 107, 64],
                                 np.float32(self.conf), np.array(self.roles))

        self.resolver.detector.detect = wider
        first = self.submit(1)
        self.assertEqual(len(first["tracks"]), 2)
        self.assertEqual(self.resolver.stats["retries"], 1)
        self.conf[1] = .31
        second = self.submit(2)
        self.assertEqual([o["xyxy"] for o in second["tracks"]], self.boxes)
        self.assertEqual(self.resolver.advance(), self.row(2))

    def test_bad_appearance_weak_score_or_wrong_role_preserves_the_original(self):
        def rejected():
            self.assertFalse(self.resolver.proposals(self.row(0), self.frame, self.active))
        self.features = self.appearance[::-1]
        rejected()
        self.features = self.appearance
        self.conf[0] = .39
        rejected()
        self.conf[0] = .81
        self.roles[0] = st.REFEREE
        rejected()
        self.roles[0] = st.PLAYER
        self.active[1].shirts = self.active[0].shirts
        rejected()

    def partial_detector(self, *, member=0, visible=60, shift=0, score=.78, duplicate=False):
        # Normalised to an off-centre player. A missing inverse flip would
        # put the returned box on the other player in the original frame.
        def detect(image):
            if image.shape[0] == 192:
                boxes = np.float32(self.boxes) - [160, 96, 160, 96]
                boxes[member, 3] = boxes[member, 1] + visible
                return st.Detections(boxes, np.float32(self.conf), np.array(self.roles))
            if image[110, 180, 0] == 40:  # wider view before reflection
                return st.Detections.empty()
            x, y, right, bottom = self.boxes[member]
            box = [426-(right-107), y-64+shift, 426-(x-107), bottom-64]
            n = 2 if duplicate else 1
            return st.Detections(np.float32([box] * n), np.float32([score] * n), np.array([st.PLAYER] * n))
        self.resolver.detector.detect = detect

    def test_mirror_retry_recovers_only_the_partial_member_in_original_coordinates(self):
        self.submit(0)
        self.submit(1)
        self.partial_detector(member=0)
        self.submit(2)
        self.partial_detector(member=1)
        first = self.submit(3)
        self.assertEqual(first["contact_splits"][0]["mirror"]["track_id"], 4)
        self.assertEqual([o["conf"] for o in first["tracks"]], [.78, .76])
        result = self.resolver.advance()
        self.assertEqual(self.resolver.stats["mirror_confirmed"], 2)
        self.assertEqual([o["xyxy"] for o in result["tracks"]], self.boxes)
        self.assertEqual([o["conf"] for o in result["tracks"]], [.81, .78])
        evidence = result["contact_splits"][0]["mirror"]
        self.assertEqual(evidence["track_id"], 5)
        self.assertEqual(evidence["partial_xyxy"], [322, 142, 356, 202])
        self.assertEqual(evidence["coverage"], 1.)

    def test_partial_cannot_start_a_pair_or_cross_a_shot_boundary(self):
        self.submit(0)
        self.submit(1)
        self.partial_detector()
        self.submit(2, segment=1)
        self.assertEqual(self.submit(3, segment=1), self.row(2, 1))
        self.assertEqual(self.resolver.stats["mirror_retries"], 0)

    def test_mirror_retry_requires_unambiguous_agreement_and_unchanged_thresholds(self):
        self.submit(0)
        self.submit(1)
        for changes in (dict(visible=44), dict(shift=14), dict(score=.39), dict(duplicate=True)):
            with self.subTest(**changes):
                self.partial_detector(**changes)
                self.assertFalse(self.resolver.proposals(self.row(2), self.frame, self.active))
        self.partial_detector()
        self.features = self.appearance[::-1]
        self.assertFalse(self.resolver.proposals(self.row(2), self.frame, self.active))

    def test_neighbour_is_never_claimed_twice_and_duplicate_evidence_is_rejected(self):
        row = self.row(0)
        row["detections"].append(dict(xyxy=self.boxes[1]))
        row["tracks"].append(dict(track_id=7, detection_index=1, xyxy=self.boxes[1]))
        self.assertFalse(self.resolver.proposals(row, self.frame, self.active))
        self.boxes.append(self.boxes[1])
        self.roles.append(st.PLAYER)
        self.conf.append(.95)
        self.assertFalse(self.resolver.proposals(self.row(0), self.frame, self.active))
