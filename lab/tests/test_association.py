"""Known-identity scenes exercise the production association code without model inference."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline.stages import ByteTrackAssociator, PLAYER, GOALKEEPER, REFEREE
from service.pipeline.tracking import shirt_chroma
from compare_tracking import KitCheck, compare_frames, unique_pairs


def step(tracker, observations, shot=0, pan=0):
    # x coordinate, appearance, confidence, role
    boxes = np.asarray([[x, 50, x + 24, 120] for x, *_ in observations])
    strong = [score >= .4 for _, _, score, _ in observations]
    feats = np.array([feat for _, feat, score, _ in observations if score >= .4], np.float32)
    camera = dict(state="ok", segment=shot, h=[1, 0, -pan, 0, 1, 0, 0, 0, 1])
    return tracker.update(boxes, [o[2] for o in observations], feats, [o[3] for o in observations], strong, camera)


def person(x, look=(1, 0), score=.9, role=PLAYER):
    return x, look, score, role


class Association(unittest.TestCase):
    def setUp(self):
        self.tracker = ByteTrackAssociator(25)

    def test_weak_boxes_can_continue_but_never_start_or_reidentify(self):
        t = self.tracker
        self.assertFalse(step(t, [person(40, score=.3)]))
        self.assertFalse(step(t, [person(41)]))  # awaiting confirmation
        before, = step(t, [person(42)])
        recovered, = step(t, [person(43, (0, 1), .35), person(300, score=.19)])
        self.assertEqual((recovered["track_id"], recovered["association"]), (before["track_id"], "recovered"))
        self.assertIsNone(recovered["appearance_cosine"])
        self.assertEqual(step(t, [person(44)])[0]["track_id"], before["track_id"])
        self.assertFalse(step(t, []))
        self.assertFalse(step(t, [person(300, score=.32)]))
        self.assertFalse(step(t, [person(46, score=.3)]))
        self.assertEqual(step(t, [person(47)])[0]["track_id"], before["track_id"])

    def test_similar_appearance_cannot_teleport_and_recovery_cannot_drift_forever(self):
        t = self.tracker
        first, = step(t, [person(40)])
        self.assertFalse(step(t, [person(1040)]))
        returned = step(t, [person(42), person(1042)])
        self.assertEqual(returned[0]["track_id"], first["track_id"])
        self.assertEqual(returned[0]["detection"], 0)
        self.assertNotEqual(returned[1]["track_id"], first["track_id"])
        for _ in range(t.weak_limit):
            self.assertEqual(step(t, [person(42, score=.25)])[0]["track_id"], first["track_id"])
        self.assertFalse(step(t, [person(42, score=.25)]))

    def test_simultaneous_pan_crossing_and_reordered_detections(self):
        t = self.tracker
        for frame in range(20):
            pan = frame * 35
            people = [person(40 + 4*frame + pan), person(116 - 4*frame + pan, (0, 1))]
            if frame % 2:
                people.reverse()
            matches = step(t, people, pan=pan)
            self.assertEqual([m["track_id"] for m in matches], [1, 2])
            self.assertEqual([m["detection"] for m in matches], [frame % 2, 1 - frame % 2])

    def test_roles_duplicates_cuts_and_expired_tracks(self):
        t = self.tracker
        a, = step(t, [person(100), person(101, score=.3)])
        self.assertFalse(step(t, [person(100, role=REFEREE)]))
        b, = step(t, [person(100, role=REFEREE)])
        self.assertNotEqual(a["track_id"], b["track_id"])
        c, = step(t, [person(100)], shot=1)
        self.assertNotIn(c["track_id"], [a["track_id"], b["track_id"]])
        for _ in range(t.max_gap + 1):
            self.assertFalse(step(t, [], shot=1))
        self.assertFalse(step(t, [person(100)], shot=1))
        self.assertNotEqual(step(t, [person(101)], shot=1)[0]["track_id"], c["track_id"])

    def test_goalkeeper_class_fluctuation_keeps_id_with_spatial_support(self):
        for i, role in enumerate([PLAYER, GOALKEEPER, PLAYER, GOALKEEPER, GOALKEEPER, PLAYER]):
            item, = step(self.tracker, [person(100 + i, role=role)])
            self.assertEqual(item["track_id"], 1)
        self.assertFalse(step(self.tracker, [person(130, role=GOALKEEPER)]))

    def test_shirt_history_separates_similar_people_when_they_exchange_positions(self):
        kits = [shirt_chroma(np.full((64, 20, 3), bgr, np.uint8))
                for bgr in [(50, 195, 80), (210, 210, 210)]]
        def observe(xs, colours):
            return self.tracker.update(np.array([[x, 0, x+24, 80] for x in xs]),
                                       [.95, .95], np.ones((2, 4), np.float32),
                                       [PLAYER]*2, [True]*2, {}, shirts=colours)
        for _ in range(6):
            observe([50, 110], kits)
        observe([61, 99], kits)
        observe([71, 89], kits)
        for _ in range(10):
            # Crops blend during the crossing. Neither side should learn the mixture.
            observe([75, 85], [np.mean(kits, axis=0)]*2)
        crossed = observe([75, 85], kits[::-1])
        self.assertEqual([(t["track_id"], t["detection"]) for t in crossed], [(1, 1), (2, 0)])

    def test_shirt_colour_is_optional_and_cannot_override_motion(self):
        self.assertIsNone(shirt_chroma(np.zeros((60, 3, 3), np.uint8)))
        for x in [100]*5 + [101]:
            result, = self.tracker.update([[x, 20, x+30, 100]], [.99], None, [PLAYER], [True], {},
                                          shirts=[[90, 98] if x == 100 else [136, 140]])
            self.assertEqual(result["track_id"], 1)  # no competing player under a lighting change
        self.assertFalse(self.tracker.update([[600, 20, 630, 100]], [.99], None, [PLAYER], [True], {},
                                             shirts=[[90, 98]]))

    def test_duplicate_role_flicker_uses_only_the_supported_weak_observation(self):
        t = self.tracker
        before, = step(t, [person(80, role=REFEREE)])
        during, = step(t, [person(82), person(82, score=.21, role=REFEREE)])
        self.assertEqual((during["track_id"], during["detection"], during["association"]),
                         (before["track_id"], 1, "recovered"))
        again, = step(t, [person(84, role=REFEREE)])
        self.assertEqual(again["track_id"], before["track_id"])

    def test_shared_box_does_not_rewrite_appearance_or_start_a_third_track(self):
        t = self.tracker
        kits = [[100, 95], [118, 135]]

        def observe(xs, colours, feats):
            return t.update(np.array([[x, 0, x+24, 80] for x in xs]), [.9]*len(xs),
                            np.float32(feats), [PLAYER]*len(xs), [True]*len(xs), {}, shirts=colours)

        for _ in range(7):
            observe([40, 96], kits, np.eye(2))
        for x in (50, 59, 64):
            observe([x, 136-x], kits, np.eye(2))
        embeddings = [track.smooth_feat.copy() for track in t.tracks]
        first, = observe([68], [kits[0]], [[1, 1]])
        self.assertEqual(first["track_id"], 1)
        self.assertEqual(t.shared, [(0, [1, 2], False)])
        self.assertFalse(observe([68], [[112, 120]], [[1, 1]]))
        self.assertEqual(t.shared, [(0, [1, 2], True)])
        for feature, track in zip(embeddings, t.tracks, strict=True):
            np.testing.assert_array_equal(feature, track.smooth_feat)
        after = observe([60, 76], kits[::-1], np.eye(2)[::-1])
        self.assertEqual([(v["track_id"], v["detection"]) for v in after], [(1, 1), (2, 0)])
        self.assertFalse(t.shared)

    def test_changing_torso_in_one_box_cannot_transfer_a_track_before_separation(self):
        t = self.tracker
        kits = [[100, 95], [118, 135]]

        def observe(xs, colours, feats):
            result = t.update([[x, 0, x+24, 80] for x in xs], [.9]*len(xs), np.float32(feats),
                              [PLAYER]*len(xs), [True]*len(xs), {}, shirts=colours)
            return [(d["track_id"], d["detection"]) for d in result]

        for x in [55]*8 + [60, 64, 66, 67, 67]:
            observe([x, 136-x], kits, np.eye(2))
        self.assertEqual(observe([68], [kits[0]], [[1, 1]]), [(1, 0)])
        # One box alternates between two clear colours beyond the entry window.
        for i in range(18):
            self.assertFalse(observe([68], [kits[1-i % 2]], [[1, 1]]))
            self.assertEqual(t.shared, [(0, [1, 2], True)])
        self.assertEqual(observe([60, 76], kits[::-1], np.eye(2)[::-1]), [(1, 1), (2, 0)])
        self.assertFalse(t.shared)

    def test_three_neighbours_with_two_boxes_flag_only_the_unresolved_pair(self):
        t = self.tracker
        for _ in range(6):
            step(t, [person(48), person(62), person(76)])
        for _ in range(2):
            step(t, [person(50), person(61), person(72)])
        two = step(t, [person(51), person(68)])
        self.assertEqual([d["track_id"] for d in two], [1, 3])
        self.assertEqual(t.shared, [(1, [2, 3], False)])
        # An overlapping weak box helps prediction while the group stays uncertain.
        split = step(t, [person(52), person(62, score=.25), person(72)])
        self.assertEqual([d["track_id"] for d in split], [1, 2, 3])
        self.assertEqual(sorted(t.shared), [(1, [2, 3], False), (2, [2, 3], False)])
        step(t, [person(52), person(62), person(72)])
        self.assertEqual(sorted(t.shared), [(1, [2, 3], False), (2, [2, 3], False)])
        # A separate second-pass measurement can then resolve the group.
        split = step(t, [person(50), person(61, score=.25), person(76)])
        self.assertEqual([d["track_id"] for d in split], [1, 2, 3])
        self.assertFalse(t.shared)

    def test_merged_shirt_cannot_steal_a_continuous_foot_position(self):
        t = self.tracker
        kits = [[100, 95], [118, 135]]
        for _ in range(8):
            t.update([[50, 30, 74, 110], [100, 14, 124, 94]], [.9]*2, np.eye(2, dtype=np.float32),
                     [PLAYER]*2, [True]*2, {}, shirts=kits)
        for x in (90, 80, 70, 60, 54):
            t.update([[50, 30, 74, 110], [x, 14, x+24, 94]], [.9]*2, np.eye(2, dtype=np.float32),
                     [PLAYER]*2, [True]*2, {}, shirts=kits)
        for kit in (kits[0], [113, 125], [112, 122]):
            current, = t.update([[50, 30, 74, 110]], [.9], np.float32([[1, 1]]),
                                [PLAYER], [True], {}, shirts=[kit])
            self.assertEqual(current["track_id"], 1)
            self.assertEqual(t.shared, [(0, [1, 2], False)])

    def test_same_kit_crossing_with_a_missing_detection_and_camera_pan(self):
        for f in range(24):
            pan = 12*f
            xs = [40+5*f+pan, 141-5*f+pan]
            if f in (9, 10, 11):
                detections = [person(xs[0])]
            else:
                detections = [person(x) for x in (xs[::-1] if f % 2 else xs)]
            observed = step(self.tracker, detections, pan=pan)
            if f >= 13:
                self.assertEqual([r["track_id"] for r in observed], [1, 2])
                self.assertEqual([r["detection"] for r in observed], [f % 2, 1-f % 2])

    def test_long_gap_requires_unbroken_patch_same_shot_role_and_appearance(self):
        rng = np.random.default_rng(71)
        patch = rng.integers(0, 255, size=(60, 26, 3), dtype=np.uint8)
        for failure in (None, "cut", "blur", "role", "look", "kit", "timeout", "unknown_camera"):
            with self.subTest(reason=failure):
                tracker = ByteTrackAssociator(10)
                stop = 65 if failure == "timeout" else 29
                for i in range(stop+1):
                    image = np.zeros((130, 300, 3), np.uint8)
                    x = 40 + max(0, i-10)
                    if not (i == 16 and failure == "blur"):
                        image[35:95, x:x+26] = patch
                    visible = i <= 10 or i >= stop-1
                    camera = dict(segment=int(failure == "cut" and i >= 16), state="ok", h=np.eye(3))
                    if failure == "unknown_camera" and i == 16:
                        camera["state"] = "unreliable"
                    role = REFEREE if failure == "role" and i > 10 else PLAYER
                    feat = [0, 1] if failure == "look" and i > 10 else [1, 0]
                    kit = [135, 130] if failure == "kit" and i > 10 else [100, 96]
                    n = int(visible)
                    result = tracker.update([[x, 35, x+26, 95]]*n, [.9]*n, np.float32([feat]*n),
                                            [role]*n, [True]*n, camera, image=image, shirts=[kit]*n)
                    if 10 < i < stop:
                        self.assertFalse(result)  # no patch-only position or early ID
                returned, = result
                self.assertEqual(returned["track_id"] == 1, failure is None)
                self.assertEqual(returned["association"] == "reconnected", failure is None)

    def test_clipped_fragments_do_not_start_a_second_track(self):
        t = self.tracker
        boxes = np.array([[600, 40, 625, 120], [631, 45, 640, 120]])
        for _ in range(3):
            observed = t.update(boxes, [.95, .91], None, [PLAYER]*2, [True]*2, {}, image_width=640)
            self.assertEqual([m["track_id"] for m in observed], [1])


class Comparison(unittest.TestCase):
    def test_withholding_a_box_does_not_hide_a_handoff_in_the_gap_check(self):
        det = dict(xyxy=[10, 50, 34, 120], cls="player", conf=.9)
        def row(i, tid, shot=0):
            return dict(frame=i, t=i/25, width=640, height=360, camera=dict(segment=shot),
                        detections=[det], tracks=[dict(det, track_id=tid)] if tid else [],
                        shared_boxes=[] if tid else [dict(candidates=[5, 6], detection_index=0, withheld=True)])
        before = [row(0, 1), row(1, 1), row(2, 2)]
        after = [row(0, 5), row(1, None), row(2, 6)]
        report = compare_frames(before, after)
        self.assertEqual(report["shared_links"], 0)
        self.assertEqual(report["links_including_short_gaps"], 1)
        self.assertEqual(report["after"]["withheld_shared_boxes"], 1)
        for name in ("before", "after"):
            self.assertEqual(report[name]["changes_including_short_gaps"], 1)
        # The first endpoint of the old 1->2 change has no assignment in the new run.
        audit = report["change_audit"]
        self.assertEqual(audit["before"]["other_unmatched"], 1)
        self.assertEqual(audit["before"]["other_stable"], 0)
        self.assertEqual(audit["after"]["other_changed"], 1)
        after[2]["shared_boxes"] = [dict(candidates=[5, 6], detection_index=0, withheld=False)]
        after[2]["tracks"][0]["detection_index"] = 0
        self.assertEqual(compare_frames(before, after)["change_audit"]["after"]["shared_endpoint"], 1)
        after[-1] = row(2, 6, shot=1)
        self.assertEqual(compare_frames(before, after)["links_including_short_gaps"], 0)
        self.assertEqual(compare_frames(before, after)["change_audit"]["after"]["changes"], 0)
        long_gap = [row(i, tid) for i, tid in enumerate([1, None, None, None, 2])]
        self.assertEqual(compare_frames(long_gap, long_gap)["links_including_short_gaps"], 0)

    def test_kit_outliers_require_an_established_history_and_exact_detection_links(self):
        check = KitCheck({1, 2}, fps=25)
        box = [12, 0, 32, 60]
        for i in range(30):
            frame = np.full((64, 48, 3), (202, 214, 205) if i < 28 else (80, 210, 135), np.uint8)
            tracks = [dict(track_id=t, frame_class="player", detection_index=0, xyxy=box)
                      for t in ([1, 2] if i >= 19 else [1])]
            check.observe(frame, dict(frame=i, detections=[dict(xyxy=box)], tracks=tracks))
        report = check.result()
        self.assertEqual(report["dominant_kit_tracks"], 1)
        self.assertEqual(report["kit_observations"], 30)
        self.assertEqual(report["minority_kit_observations"], 2)

    def test_kit_proxy_requires_sustained_evidence_and_ignores_officials_and_gaps(self):
        check = KitCheck({1}, fps=25)
        people = [dict(track_id=i, xyxy=[12, 0, 32, 60]) for i in (1, 2)]
        def add(first, count, colour):
            frame = np.full((64, 48, 3), colour, np.uint8)
            for i in range(first, first + count):
                check.observe(frame, dict(frame=i, tracks=people))
        add(0, 20, (202, 214, 205))
        add(20, 20, (138, 180, 160))  # ambiguous
        add(40, 19, (80, 210, 135))
        add(90, 19, (80, 210, 135))
        self.assertEqual(check.result()["both_kits"], 0)
        add(109, 1, (80, 210, 135))
        self.assertEqual(check.result()["both_kits"], 1)

    def test_counts_only_common_unambiguous_links_and_rejects_misalignment(self):
        detection = dict(xyxy=[10, 50, 34, 120], cls="player", conf=.9)
        self.assertEqual(unique_pairs([detection], [detection, detection]), {})
        def row(frame, tid):
            return dict(frame=frame, t=frame/25, width=640, height=360, camera=dict(segment=0),
                        detections=[detection], tracks=[dict(detection, track_id=tid)] if tid else [])
        old = [row(0, 1), row(1, 2), row(2, 2)]
        new = [row(0, 7), row(1, 7), row(2, None)]
        report = compare_frames(old, new)
        self.assertEqual(report["shared_links"], 1)
        self.assertEqual(report["before"]["id_changes"], 1)
        self.assertEqual(report["after"]["id_changes"], 0)
        with self.assertRaises(ValueError):
            compare_frames(old, new[:-1])
        with self.assertRaises(ValueError):
            compare_frames(old, [dict(new[0], detections=[]), *new[1:]])
