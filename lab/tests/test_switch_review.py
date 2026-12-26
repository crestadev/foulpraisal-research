"""Known IDs on a synthetic crossing, with one coarse box drifting between them."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_tracking import KitCheck, _lime_white, compare_frames
from switch_review import SwitchReview


def scene():
    rng = np.random.default_rng(83)
    image = np.zeros((100, 100, 3), np.uint8)
    # Texture for optical flow. Each torso is visible even when the boxes overlap.
    image[12:84, 28:44] = rng.integers(165, 255, (72, 16, 1))
    image[12:84, 46:62, 1] = rng.integers(160, 255, (72, 16))
    rows = []
    for frame, x in enumerate((20, 20, 29, 38, 38)):
        tracks = [dict(track_id=tid, xyxy=[left, 12, left+32, 84], frame_class="player",
                       conf=.9, association="contact", detection_index=None)
                  for tid, left in ((6, 20), (7, 38))]
        shared = dict(candidates=[6, 7], detection_index=1, withheld=False)
        rows.append(dict(frame=frame, t=frame/25, width=100, height=100, camera=dict(segment=0),
                         detections=[dict(cls="ball", conf=.9, xyxy=[2, 2, 4, 4]),
                                     dict(cls="player", conf=.8, xyxy=[x, 12, x+32, 84])],
                         tracks=tracks, contact_splits=[dict(candidates=[6, 7], original_shared=[shared])]))
    return image, rows


def review(image, rows):
    raw = compare_frames(rows, rows)["switch_review"]["after"]
    check = KitCheck({6, 7}, fps=25)
    audit = SwitchReview(raw["events"], _lime_white)
    for row in rows:
        audit.observe(image, row, check.observe(image, row))
    return audit.result()


class ReviewTests(unittest.TestCase):
    def test_crossover_keeps_the_unfiltered_detector_path_and_original_counts(self):
        image, rows = scene()
        report = compare_frames(rows, rows)
        self.assertEqual(report["after"]["changes_including_short_gaps"], 1)
        self.assertEqual(report["change_audit"]["after"]["changes"], 1)
        raw = report["switch_review"]["after"]
        self.assertTrue(raw["needs_review"])
        self.assertFalse(raw["source_checked"])
        self.assertEqual(raw["remaining_flags"], 1)
        self.assertEqual(raw["events"][0]["detection_indices"], [1, 1, 1])
        result = review(image, rows)
        self.assertFalse(result["needs_review"])
        self.assertEqual(result["raw_flags"], 1)
        self.assertEqual(result["likely_detector_crossovers"], 1)
        event, = result["events"]
        self.assertEqual(event["window"], [0, 4])
        self.assertEqual(event["motion"]["checks"], 16)
        self.assertEqual(event["kits"], {"6": "white", "7": "lime"})

    def test_single_frame_swap_is_not_excused_by_both_ids_being_present(self):
        image, rows = scene()
        a, b = rows[2]["tracks"]
        a["track_id"], b["track_id"] = 7, 6
        result = review(image, rows)
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["remaining_flags"], 1)
        self.assertEqual(result["events"][0]["reason"], "kit_changed_or_unclear")
        self.assertEqual([e["frame"] for e in result["kit_exchange_alerts"]], [2, 3])

    def test_permanent_exchange_can_fool_detector_links_but_still_raises_an_alert(self):
        image, rows = scene()
        for row in rows[3:]:
            a, b = row["tracks"]
            a["track_id"], b["track_id"] = 7, 6
        result = review(image, rows)
        self.assertEqual(result["raw_flags"], 0)
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["kit_exchange_alerts"], [dict(frame=3, ids=[6, 7])])

    def test_direct_handoff_is_never_reclassified(self):
        image, rows = scene()
        rows[2]["tracks"].pop()
        result = review(image, rows)
        self.assertEqual(result["remaining_flags"], 1)
        self.assertEqual(result["events"][0]["reason"], "direct_change")

    def test_reliable_texture_disagrees_with_motion_despite_constant_colours(self):
        image, rows = scene()
        # Shift an otherwise plausible box in the context frame while pixels stay still.
        rows[0]["tracks"][0]["xyxy"] = [20, 25, 52, 97]
        result = review(image, rows)
        self.assertEqual(result["remaining_flags"], 1)
        self.assertEqual(result["events"][0]["reason"], "motion_inconclusive")

    def test_two_frames_need_evidence_for_both_merges(self):
        image, rows = scene()
        rows.insert(3, dict(rows[2]))
        for i, row in enumerate(rows):
            row.update(frame=i, t=i/25)
        result = review(image, rows)
        event, = result["events"]
        self.assertEqual(event["motion"]["checks"], 20)
        self.assertEqual([m["frame"] for m in event["merges"]], [2, 3])
        rows[3]["contact_splits"] = []
        self.assertEqual(review(image, rows)["remaining_flags"], 1)

    def test_uncertain_evidence_stays_open(self):
        for case in ("same_kit", "weak", "unsupported", "different_merge", "cut", "edge",
                     "unresolved", "missing", "duplicate", "no_texture"):
            with self.subTest(case=case):
                image, rows = scene()
                if case == "same_kit":
                    image[:, 46:62] = image[:, 28:44]
                elif case == "weak":
                    rows[2]["tracks"][1]["conf"] = .2
                elif case == "unsupported":
                    rows[2]["contact_splits"] = []
                elif case == "different_merge":
                    rows[2]["contact_splits"][0]["original_shared"][0]["detection_index"] = 0
                elif case == "cut":
                    rows[0]["camera"]["segment"] = 1
                elif case == "edge":
                    rows.pop()
                elif case == "unresolved":
                    rows[2]["shared_boxes"] = [dict(candidates=[6, 7], withheld=True, detection_index=1)]
                elif case == "missing":
                    rows[0]["tracks"].pop()
                elif case == "duplicate":
                    rows[0]["tracks"].append(rows[0]["tracks"][1])
                elif case == "no_texture":
                    image[:, :45] = 225
                    image[:, 45:] = (0, 225, 0)
                result = review(image, rows)
                self.assertTrue(result["needs_review"])
                self.assertEqual(result["remaining_flags"], 1)
                self.assertEqual(result["likely_detector_crossovers"], 0)
                if case == "no_texture":
                    self.assertEqual(result["events"][0]["reason"], "motion_inconclusive")
