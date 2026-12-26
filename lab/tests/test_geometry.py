"""Geometry checks with known line locations and artificial occlusions."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import calibration as cal, camera, geometry, run
from service.pipeline import movement, report


class PitchAlignment(unittest.TestCase):
    def setUp(self):
        self.image = np.full((220, 300, 3), (44, 116, 58), np.uint8)
        self.lines = [np.column_stack([np.arange(160), np.full(160, 80)]),
                      np.column_stack([np.full(160, 80), np.arange(160)])]
        self.true = np.array([142, 106])
        self.initial = np.array([[1., 0, 65], [0, 1., 22], [0, 0, 1.]])

    def refine(self, click=(145, 102)):
        return geometry.refine_intersection(self.image, self.initial, np.array([80, 80]), click, self.lines)

    def test_corrects_two_crossing_stripes_with_a_partial_obstruction(self):
        cv2.line(self.image, (10, 106), (285, 106), (245, 245, 245), 3)
        cv2.line(self.image, (142, 10), (142, 202), (245, 245, 245), 3)
        self.image[100:120, 158:189] = 40
        np.testing.assert_allclose(self.refine(), self.true, atol=.5)
        self.assertIsNone(self.refine(click=(115, 124)))

    def test_blank_parallel_and_unrelated_edges_do_not_move_clicks(self):
        self.assertIsNone(self.refine())
        cv2.line(self.image, (10, 106), (285, 106), (245, 245, 245), 3)
        self.assertIsNone(self.refine())
        self.lines[1] = self.lines[0].copy()
        self.assertIsNone(self.refine())
        self.image[:] = 225
        self.assertIsNone(self.refine())

    def test_only_plans_usable_marked_frames_of_the_same_shot(self):
        motion = camera.CameraMotion.static(10)
        pitch = np.array([[0, 0], [105, 0], [105, 68], [0, 68], [52.5, 34], [16.5, 13.84]])
        image = 8*pitch + 30
        fit = cal.fit_calibration(image, pitch)
        payload = dict(image_points=image.tolist(), pitch_points=pitch.tolist(), frame_indices=[1, 2, 1, 3, 4, 5])
        motion.state[2] = camera.LOST_TRACKING
        motion.segment[4:] = 1
        plan = geometry.alignment_plan({"0": payload}, motion, {0: fit}, run.point_frames)
        self.assertEqual(sorted(plan), [1, 3])
        self.assertEqual([p[1] for p in plan[1]], [0, 2])
        self.assertFalse(geometry._accept_fit(fit, fit))
        self.assertFalse(geometry._accept_fit(fit, None))

    def test_incomplete_leave_one_out_checks_cannot_justify_a_new_fit(self):
        pitch = np.array([[0, 0], [105, 0], [105, 68], [0, 68], [52.5, 34], [16.5, 13.84]])
        image = 8*pitch + 30
        better = cal.fit_calibration(image, pitch)
        image[-1] += 1
        previous = cal.fit_calibration(image, pitch)
        self.assertTrue(geometry._accept_fit(previous, better))
        old, new = cal.assess(previous), cal.assess(better)
        with patch.object(cal, "assess", side_effect=[dict(old, leave_one_out_m=None), new]):
            self.assertFalse(geometry._accept_fit(previous, better))
        new["leave_one_out_m"]["failed_folds"] = 1
        with patch.object(cal, "assess", side_effect=[old, new]):
            self.assertFalse(geometry._accept_fit(previous, better))


class FootEvidence(unittest.TestCase):
    def setUp(self):
        self.image = np.full((140, 180, 3), (42, 120, 57), np.uint8)
        self.person = dict(track_id=4, frame_class="player", xyxy=[50, 20, 90, 105], association="primary", conf=.9)
        self.row = dict(tracks=[self.person])
        self.image[75:102, 55:62] = 235
        self.image[75:99, 77:83] = 230

    def test_lowest_connected_boot_ignores_a_detached_speck(self):
        self.image[105, 70] = 10
        self.assertEqual(geometry.boot_edge(self.image, self.person["xyxy"]), 101)
        self.assertEqual(list(geometry.foot_observations(self.image, self.row)), [("4", 103.)])

    def test_stays_with_box_on_lines_blank_turf_and_at_image_boundary(self):
        self.assertIsNone(geometry.boot_edge(self.image, [50, 20, 90, 135]))
        self.image[97:103, :] = 240
        self.assertIsNone(geometry.boot_edge(self.image, self.person["xyxy"]))
        self.image[:] = (42, 120, 57)
        self.assertIsNone(geometry.boot_edge(self.image, self.person["xyxy"]))
        self.image[:] = 178
        self.assertIsNone(geometry.boot_edge(self.image, self.person["xyxy"]))

    def test_skips_contacts_groups_and_other_players_covering_the_feet(self):
        for row in [dict(tracks=[dict(self.person, association="contact")]),
                    dict(tracks=[dict(self.person, conf=.15)]),
                    dict(self.row, shared_boxes=[dict(candidates=[2, 4])]),
                    dict(tracks=[self.person, dict(self.person, track_id=7, xyxy=[81, 65, 108, 128])])]:
            self.assertFalse(list(geometry.foot_observations(self.image, row)))

    def test_foot_refinement_cannot_restore_invalid_or_occluded_positions(self):
        points = [[0, 0], [105, 0], [105, 68], [0, 68]]
        fit = cal.fit_calibration(points, points)
        track = dict(team=1, frames=np.arange(6), foot_px=[[45, 30], [45, 40], [45, 40], [45, 72], [45, 40], [45, 40]],
                     boot_y=[29, 39, 42, 66, 80, np.nan], shared=[False, True, False, False, False, False],
                     contact=[False, False, True, False, False, False])
        samples = {}
        report.analyse_match(movement.Timeline.from_fps(25, 6), {4: track}, camera.CameraMotion.static(6),
                             {0: fit}, samples_out=samples)
        s = samples[4]
        self.assertEqual(s["boot_used"].tolist(), [True, False, False, False, False, False])
        self.assertEqual(s["reason"][1:4], ["identity_uncertain", "feet_occluded", "outside_pitch"])
        self.assertTrue(np.isnan(s["xy"][1:4]).all())
        np.testing.assert_allclose(s["xy"][[0, 4, 5]], [[45, 29], [45, 40], [45, 40]])
        self.assertEqual(track["foot_px"][0][1], 30)
