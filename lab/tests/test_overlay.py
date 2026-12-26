import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import export
from service.pipeline.camera import CameraMotion


class Overlay(unittest.TestCase):
    def test_shared_box_shows_possibilities_without_implying_individual_measurements(self):
        box = [20, 30, 45, 90]
        one = dict(track_id=2, detection_index=0, xyxy=box)
        shared = dict(detection_index=0, candidates=[1, 2])
        row = dict(detections=[dict(xyxy=box)], tracks=[one], shared_boxes=[shared])
        estimate = dict(track_id=1, estimated=True, xyxy=[65, 30, 90, 90])
        self.assertEqual(export._display_people(row, [estimate]), [dict(candidates=[1, 2], xyxy=box)])
        self.assertEqual(row["tracks"], [one])
        row["tracks"] = []
        self.assertEqual(export._display_people(row, []), [dict(candidates=[1, 2], xyxy=box)])
        self.assertEqual(export._display_people(dict(tracks=[one]), [estimate]), [one, estimate])

    def test_overlapping_recovery_draws_one_group_and_leaves_raw_boxes_intact(self):
        boxes = [[20, 30, 45, 90], [30, 25, 53, 87]]
        row = dict(detections=[dict(xyxy=b) for b in boxes],
                   tracks=[dict(track_id=i+1, detection_index=i, xyxy=b) for i, b in enumerate(boxes)],
                   shared_boxes=[dict(detection_index=i, candidates=[1, 2]) for i in range(2)])
        self.assertEqual(export._display_people(row, []), [dict(candidates=[1, 2], xyxy=[20, 25, 53, 90])])
        self.assertEqual(boxes, [[20, 30, 45, 90], [30, 25, 53, 87]])

    def test_dense_and_edge_labels_stay_separate_and_above_controls(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        boxes = [(-5, 0, 15, 65), (614, 300, 642, 362)] + [(300 + i, 220, 320 + i, 290) for i in range(8)]
        labels = [(box, (255, 255, 255), export._label_lines(f"T{i} ~8", (18, 12))) for i, box in enumerate(boxes)]
        rects = export._draw_labels(frame, labels, boxes, ["camera", "jersey"])
        self.assertEqual(len(rects), len(boxes))
        for x, y, right, bottom in rects:
            self.assertTrue(0 <= x < right <= 640 and 38 <= y < bottom <= 360 * 0.78)
        self.assertFalse(any(export._intersects(a, b) for a, b in combinations(rects, 2)))

    def test_zero_is_measured_and_missing_never_inherits_distance(self):
        self.assertEqual(export._label_lines("T1", (0, 0)), ["T1  0.0 m", "0.0 km/h"])
        self.assertEqual(export._label_lines("T1", (None, 4)), ["T1  4.0 m"])
        self.assertEqual(export._label_lines("T1", (2, None)), ["T1", "2.0 km/h"])
        self.assertEqual(export._label_lines("T1", (None, None)), ["T1"])
        self.assertEqual(export._label_lines("", (None, None)), [])
        self.assertEqual(export._label_lines("", None), [])

    def test_motion_table_only_uses_valid_measurements_from_this_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "movement_observations.csv"
            path.write_text("track_id,frame,speed_kmh,cumulative_distance_m\n1,0,0,3\n1,1,,\n1,2,nan,inf\n2,0,-1,0\n")
            self.assertEqual(export._motion_table(folder), {
                (1, 0): (0, 3), (1, 1): (None, None), (1, 2): (None, None), (2, 0): (None, 0)})
            path.write_text("track_id,frame,speed_kmh\n1,0,7.5\n")
            self.assertEqual(export._motion_table(folder), {(1, 0): (7.5, None)})

    def test_only_accepted_numbers_can_be_shown(self):
        results = [None, dict(status="unreadable", candidate_number=14), dict(status="abstain", number=17),
                   dict(status="number", number=None), dict(status="number", number=True),
                   dict(status="number", number=100), dict(status="number", number=23)]
        report = {"players": {str(i): {"jersey_advisory": r} for i, r in enumerate(results)}}
        self.assertEqual(export._shirt_suggestions(report), {6: "~23"})

    def test_tiny_frame_does_not_clip_or_overwrite_a_label(self):
        self.assertIsNone(export._label_rect((0, 0, 5, 5), (25, 12), (0, 0, 12, 12), [], []))

    def test_panning_labels_follow_track_ids_when_order_and_fields_change(self):
        layout = export.LabelLayout()
        frame = np.zeros((720, 1280, 3), np.uint8)
        previous = {}
        for i in range(30):
            ids = [22, 7, 11] if i % 2 else [11, 7, 22]
            boxes = [(x + 3*i, 280, x + 3*i + 28, 351) for x in ({7: 501, 11: 458, 22: 551}[tid] for tid in ids)]
            labels = [(b, (255, 255, 255), export._label_lines(f"T{tid}", (None if i % 2 else 10, 13)))
                      for tid, b in zip(ids, boxes)]
            rects = export._draw_labels(frame, labels, boxes, ["frame"], layout=layout, ids=ids, index=i)
            self.assertEqual(len(rects), len(boxes))
            self.assertFalse(any(export._intersects(a, b) for a, b in combinations(rects, 2)))
            for tid, rect in zip(ids, rects):
                if tid in previous:
                    self.assertLessEqual(abs(rect[0] - previous[tid][0] - 3), 5)
                    self.assertLessEqual(abs(rect[1] - previous[tid][1]), 5)
                previous[tid] = rect

    def test_missing_tracks_leave_no_ghosts_and_cuts_clear_previous_slots(self):
        layout = export.LabelLayout()
        bounds = (4, 4, 636, 320)
        box = (300, 155, 335, 216)
        layout.arrange([(1, box, (140, 55))], bounds, [box], 0, 0)
        self.assertFalse(layout.arrange([], bounds, [], 1, 0))
        small = [(1, box, (44, 24))]
        expected = export.LabelLayout().arrange(small, bounds, [box], 2, 1)
        self.assertEqual(layout.arrange(small, bounds, [box], 2, 1), expected)
        layout.arrange([(1, box, (140, 55))], bounds, [box], 3, 1)
        self.assertEqual(layout.arrange(small, bounds, [box], 11, 1), expected)

    def test_gap_estimates_are_bounded_separate_and_never_drawn_over_an_observation(self):
        track = dict(frames=[0, 2, 6], boxes=[50, 20, 80, 100, 56, 20, 86, 100, 62, 20, 92, 100], conf=[.9]*3)
        raw = SimpleNamespace(camera=CameraMotion.static(7), tracks={3: track}, width=640, height=360)
        timeline = SimpleNamespace(t=np.arange(7)/25)
        boxes = export._gap_boxes(raw, timeline)
        self.assertEqual(list(boxes), [1])
        self.assertEqual(boxes[1], [dict(track_id=3, xyxy=[53, 20, 83, 100], estimated=True)])
        self.assertEqual(track["frames"], [0, 2, 6])
        real = [dict(track_id=9, xyxy=[54, 20, 84, 100])]
        self.assertEqual(export._visible_tracks(real, boxes[1]), real)
        raw.camera.segment[2:] = 1
        self.assertEqual(export._gap_boxes(raw, timeline), {})
        raw.camera.segment[:] = 0
        raw.camera.state[1] = "lost_tracking"
        self.assertEqual(export._gap_boxes(raw, timeline), {})
        raw.camera.state[1] = "ok"
        track["boxes"][4:8] = [340, 20, 370, 100]
        self.assertEqual(export._gap_boxes(raw, timeline), {})


if __name__ == "__main__":
    unittest.main()
