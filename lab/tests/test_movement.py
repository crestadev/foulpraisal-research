import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from service.pipeline import calibration as cal
from service.pipeline import camera as cam
from service.pipeline import movement as mv
from service.pipeline import report as rp
from test_calibration import CORNERS, to_pixels

FPS = 29.97
CAL = cal.fit_calibration(to_pixels(CORNERS), CORNERS)
HALF = [[0, 0], [52.5, 0], [0, 68], [52.5, 68]]
CAL_HALF = cal.fit_calibration(to_pixels(HALF), HALF)


def timeline(n):
    return mv.Timeline.from_fps(FPS, n)


def path(speed_kmh, start=(10.0, 20.0), direction=(1.0, 0.0)):
    v = np.asarray(speed_kmh, float) / 3.6 / FPS
    steps = np.outer(v, direction)
    steps[0] = 0
    return np.asarray(start) + np.cumsum(steps, axis=0)


def track(xy, team=1, noise_px=1.0, seed=0, drop=(), offsets=None):
    n = len(xy)
    px = to_pixels(xy) + np.random.default_rng(seed).normal(scale=noise_px, size=(n, 2))
    if offsets is not None:
        px = px + offsets
    frames = np.array([f for f in range(n) if f not in set(drop)])
    return dict(team=team, frames=frames, foot_px=px[frames])


def run(tracks, n, camera=None, cals=None, cfg=mv.MovementConfig()):
    tl = timeline(n)
    camera = camera or cam.CameraMotion.static(n)
    out = {}
    for pid, tr in tracks.items():
        xy, reason = mv.project_samples(tr["frames"], tr["foot_px"], camera, cals or {0: CAL}, cfg.include_extrapolated)
        out[pid] = mv.analyse_track(tl.t[tr["frames"]], xy, cfg), reason
    return out


class SpeedDistanceAndMissing(unittest.TestCase):
    def test_rejected_time_is_unavailable_while_stationary_time_counts(self):
        t = np.arange(121) / 30
        for velocity, seconds, metres in [(13, 0, None), (0, 4, 0)]:
            r = mv.analyse_track(t, np.c_[t * velocity, t * 0])
            self.assertEqual(r["observed_seconds"], seconds)
            self.assertEqual(r["distance_m"], metres)
            self.assertEqual(r["rejected_steps"], 0 if seconds else 8)
            if not seconds:
                self.assertIsNone(r["avg_speed_kmh"])
                self.assertEqual(r["used_samples"], 0)
                self.assertTrue(np.isnan(r["cumulative_distance_m"]).all())

    def test_only_valid_intervals_count_toward_average_and_sample_coverage(self):
        t = np.arange(121) / 30
        r = mv.analyse_track(t, np.c_[np.minimum(t, 1) * 13 + np.maximum(0, t - 1) * 5, t * 0])
        self.assertGreater(r["rejected_steps"], 0)
        self.assertAlmostEqual(r["observed_seconds"], 4 - 0.5 * r["rejected_steps"])
        self.assertAlmostEqual(r["avg_speed_kmh"], r["distance_m"] * 3.6 / r["observed_seconds"])
        self.assertTrue(np.isnan(r["cumulative_distance_m"][:15]).all())
        self.assertAlmostEqual(r["cumulative_distance_m"][-1], r["distance_m"])

    def test_short_untrusted_gap_excludes_both_time_and_distance(self):
        t = np.arange(121) / 30
        xy = np.c_[5 * t, t * 0]
        xy[36:47] = np.nan
        r = mv.analyse_track(t, xy)
        self.assertAlmostEqual(r["observed_seconds"], 3.6)
        self.assertAlmostEqual(r["distance_m"], 18)
        self.assertTrue(np.isnan(r["cumulative_distance_m"][36:47]).all())

    def test_report_splits_at_missing_frame_and_camera_cut(self):
        n = 181
        camera = cam.CameraMotion.static(n)
        camera.segment[120:] = 1
        tracks = {1: track(path([18.0] * n), noise_px=0, drop=[60])}
        report = rp.analyse_match(timeline(n), tracks, camera, {0: CAL, 1: CAL})
        row = report["players"]["1"]
        self.assertEqual(row["runs"], 3)
        self.assertAlmostEqual(row["observed_seconds"], 177 / FPS, delta=0.01)
        self.assertAlmostEqual(row["visible_seconds"], 180 / FPS, delta=0.01)
        self.assertAlmostEqual(row["total_distance"], 177 * 5 / FPS, delta=0.01)

    def test_shared_box_splits_movement_before_fitting_even_with_valid_calibration(self):
        n = 181
        positions = path([18.] * n)
        positions[90:, 0] += 1.5
        person = track(positions, noise_px=0)
        person["shared"] = np.arange(n) == 90
        samples = {}
        report = rp.analyse_match(timeline(n), {1: person}, cam.CameraMotion.static(n), {0: CAL},
                                  samples_out=samples)
        row, s = report["players"]["1"], samples[1]
        self.assertEqual(row["runs"], 2)
        self.assertEqual(row["detections"], n)
        self.assertEqual(row["missing_by_reason"]["identity_uncertain"], 1)
        self.assertEqual(s["reason"][90], "identity_uncertain")
        for key in ("xy", "speed_kmh", "cumulative_distance_m"):
            self.assertTrue(np.isnan(s[key][90]).all())
        self.assertEqual(s["run_id"][89:92].tolist(), [1, 0, 2])
        self.assertAlmostEqual(row["total_distance"], 178 * 5 / FPS, delta=.01)
        self.assertAlmostEqual(row["avg_speed_kmh"], 18., delta=.01)
        rp.analyse_match(timeline(n), {1: person}, cam.CameraMotion.static(n), {}, samples_out=samples)
        self.assertEqual(samples[1]["reason"][90], "segment_not_calibrated")

    def test_short_track_has_no_frame_measurements(self):
        t = np.arange(46) / 30
        r = mv.analyse_track(t, np.c_[5 * t, t * 0])
        self.assertIsNone(r["avg_speed_kmh"])
        self.assertEqual(set(r["movement_reason"]), {"insufficient_observation"})
        for column in ("speed_kmh", "cumulative_distance_m"):
            self.assertTrue(np.isnan(r[column]).all())

    def test_resolved_id_does_not_imply_verified_feet(self):
        n = 181
        person = track(path([18.] * n), noise_px=0)
        person["contact"] = np.arange(n) == 90
        samples = {}
        report = rp.analyse_match(timeline(n), {1: person}, cam.CameraMotion.static(n), {0: CAL},
                                  samples_out=samples)
        self.assertEqual(samples[1]["reason"][90], "feet_occluded")
        self.assertTrue(np.isnan(samples[1]["speed_kmh"][90]))
        self.assertTrue(np.isnan(samples[1]["cumulative_distance_m"][90]))
        self.assertEqual(report["players"]["1"]["runs"], 2)

    def test_speed_and_distance_use_real_fps_and_match_ground_truth(self):
        n = 300
        res = run({1: track(path([18.0] * n), seed=1), 2: track(path([25.2] * n, (5, 40)), seed=2)}, n)
        duration = (n - 1) / FPS
        for pid, kmh in ((1, 18.0), (2, 25.2)):
            r = res[pid][0]
            self.assertEqual(r["status"], "measured")
            self.assertAlmostEqual(r["distance_m"], kmh / 3.6 * duration, delta=0.04 * kmh / 3.6 * duration)
            self.assertAlmostEqual(r["avg_speed_kmh"], kmh, delta=0.04 * kmh)
            self.assertAlmostEqual(r["max_speed_kmh"], kmh, delta=0.08 * kmh)

    def test_stationary_player_is_a_measured_zero_not_unavailable(self):
        n = 300
        r = run({1: track(np.tile([50.0, 30.0], (n, 1)), noise_px=1.0)}, n)[1][0]
        self.assertEqual(r["status"], "measured")
        self.assertLessEqual(r["distance_m"], 0.5)
        self.assertLess(r["max_speed_kmh"], 3.0)

    def test_player_with_no_trusted_samples_is_unavailable_not_zero(self):
        n = 300
        outside = np.tile([300.0, 300.0], (n, 1))
        r = run({1: track(outside)}, n)[1][0]
        self.assertEqual(r["status"], "insufficient_observation")
        for key in ("distance_m", "avg_speed_kmh", "max_speed_kmh", "sprints"):
            self.assertIsNone(r[key])

    def test_missing_portion_is_reported_as_observed_distance_only(self):
        n = 300
        res = run({1: track(path([18.0] * n), drop=range(100, 200), seed=3)}, n)[1][0]
        observed = (res["observed_seconds"])
        self.assertAlmostEqual(res["observed_seconds"], 199 / FPS + 0, delta=0.5 + 1.0 / FPS * 2)
        self.assertAlmostEqual(res["distance_m"], 5.0 * observed, delta=0.05 * 5.0 * observed)
        self.assertLess(res["distance_m"], 0.75 * 5.0 * (n - 1) / FPS)
        self.assertEqual(res["runs"], 2)

    def test_extrapolated_positions_are_excluded_by_default(self):
        n = 400
        xy = path([18.0] * n, start=(20.0, 30.0))
        tr = {1: track(xy)}
        default = run(tr, n, cals={0: CAL_HALF})[1]
        trusted_x = xy[:, 0] <= 52.5
        self.assertGreater(sum(r == cal.EXTRAPOLATED for r in default[1]), 0)
        self.assertLess(default[0]["observed_seconds"], 0.8 * (n / FPS))
        self.assertLess(default[0]["distance_m"], 0.65 * 5.0 * (n - 1) / FPS)
        allowed = run(tr, n, cals={0: CAL_HALF}, cfg=mv.MovementConfig(include_extrapolated=True))[1][0]
        self.assertGreater(allowed["distance_m"], default[0]["distance_m"] + 10)

    def test_jump_between_tracks_is_a_discontinuity_and_adds_no_distance(self):
        n = 300
        a, b = path([18.0] * 150), path([18.0] * 150, start=(10.0, 55.0))
        r = run({1: track(np.vstack([a, b]))}, n)[1][0]
        self.assertEqual(r["discontinuities"], 1)
        self.assertEqual(r["runs"], 2)
        self.assertAlmostEqual(r["distance_m"], 5.0 * 2 * 149 / FPS, delta=0.08 * 5.0 * 2 * 149 / FPS)

    def test_single_frame_glitch_is_rejected(self):
        n = 300
        xy = path([18.0] * n)
        clean = run({1: track(xy, seed=5)}, n)[1][0]["distance_m"]
        xy[120] += [0, 25]
        glitch = run({1: track(xy, seed=5)}, n)[1][0]
        self.assertAlmostEqual(glitch["distance_m"], clean, delta=0.03 * clean)
        self.assertGreaterEqual(glitch["missing"]["implausible_displacement"], 1)


class MovementFit(unittest.TestCase):
    def test_constant_speed_bend_preserves_distance_at_different_frame_rates(self):
        for fps in (25, 50):
            with self.subTest(fps=fps):
                t = np.arange(10 * fps + 1) / fps
                xy = np.c_[4 * np.cos(t), 4 * np.sin(t)]
                xy[:, 1] += .12 * np.sin(2 * np.pi * 2.3 * t)
                r = mv.analyse_track(t, xy)
                self.assertAlmostEqual(r["distance_m"], 40, delta=.5)
                self.assertLess(np.nanmean(abs(r["speed_kmh"] - 14.4)), .25)
                self.assertTrue(np.all(np.diff(r["cumulative_distance_m"]) >= 0))
                self.assertAlmostEqual(r["cumulative_distance_m"][-1], r["distance_m"])

    def test_path_includes_turns_inside_a_step(self):
        t = np.array([0., .2, .4, .5, .9, 1.])
        xy = np.c_[[0., 1., 0., 0., 0., 0.], np.zeros(len(t))]
        distance, valid, seconds, rejected = mv._distance_profile(t, xy, mv.MovementConfig())
        np.testing.assert_allclose(distance, [0, 1, 2, 2, 2, 2])
        self.assertTrue(valid.all())
        self.assertEqual((seconds, rejected), (1., 0))

    def test_brief_foot_errors_do_not_create_a_false_sprint(self):
        t = np.arange(251) / 25
        xy = np.c_[t * 3, t * 4]
        for i in (50, 90, 125, 192):
            xy[i:i+3, 1] += [.4, .8, .4]
        r = mv.analyse_track(t, xy)
        self.assertEqual(r["observed_seconds"], 10)
        self.assertEqual(r["sprints"], 0)
        self.assertLess(r["max_speed_kmh"], 18.5)
        self.assertAlmostEqual(r["distance_m"], 50, delta=.05)

    def test_irregular_times_and_change_of_origin_preserve_velocity(self):
        t = np.r_[0., np.cumsum(np.tile([.025, .060, .035], 80))]
        xy = np.c_[t * 3, t * -4]
        r = mv.analyse_track(t + 7200, xy + [12, 58])
        self.assertAlmostEqual(r["distance_m"], 5*t[-1], places=5)
        np.testing.assert_allclose(r["speed_kmh"][20:-20], 18, atol=1e-5)
        self.assertTrue(np.isnan(r["speed_kmh"][[0, -1]]).all())

    def test_neither_side_of_a_gap_changes_the_other_fit(self):
        t = np.arange(201) / 25
        xy = np.c_[t, 2*t]
        xy[100] = np.nan
        original = mv.analyse_track(t, xy)
        xy[101:] *= 2.5
        changed = mv.analyse_track(t, xy)
        for metric in ("speed_kmh", "cumulative_distance_m"):
            np.testing.assert_allclose(original[metric][:100], changed[metric][:100], equal_nan=True)
            self.assertTrue(np.isnan(changed[metric][100]))
        self.assertAlmostEqual(changed["cumulative_distance_m"][101], changed["cumulative_distance_m"][99])
        self.assertEqual(changed["runs"], 2)

    def test_sparse_run_does_not_invent_instantaneous_speeds(self):
        t = np.arange(4) * .4
        r = mv.analyse_track(t, np.c_[t, t * 0], mv.MovementConfig(min_observed_s=1))
        self.assertAlmostEqual(r["distance_m"], 1.2)
        self.assertIsNone(r["max_speed_kmh"])
        self.assertTrue(np.isnan(r["speed_kmh"]).all())


class Sprints(unittest.TestCase):
    def count(self, profile):
        n = len(profile)
        return run({1: track(path(profile), seed=4)}, n)[1][0]["sprints"]

    def kmh(self, seconds, v):
        return [v] * int(seconds * FPS)

    def test_sustained_sprint_counts_once_and_brief_spike_does_not(self):
        self.assertEqual(self.count(self.kmh(4, 10) + self.kmh(3, 26) + self.kmh(4, 10)), 1)
        self.assertEqual(self.count(self.kmh(4, 10) + self.kmh(0.3, 34) + self.kmh(4, 10)), 0)

    def test_two_sprints_separated_by_slow_running(self):
        self.assertEqual(self.count(self.kmh(3, 8) + self.kmh(2.5, 26) + self.kmh(3, 8) + self.kmh(2.5, 26) + self.kmh(3, 8)), 2)

    def test_hysteresis_keeps_one_event_while_speed_stays_above_exit_threshold(self):
        wobble = [22.5 + 2.0 * np.sin(2 * np.pi * i / (1.5 * FPS)) * 1.0 for i in range(int(5 * FPS))]  # 20.5 to 24.5, enters then dips
        wobble[int(2 * FPS):int(3.5 * FPS)] = [18.0] * len(wobble[int(2 * FPS):int(3.5 * FPS)])
        self.assertEqual(self.count(self.kmh(3, 8) + wobble + self.kmh(3, 8)), 1)

    def test_detector_requires_real_duration_not_frame_count(self):
        t = np.arange(0, 4, 0.1)
        fast = np.where((t >= 1) & (t < 1.6), 30.0, 8.0)
        self.assertEqual(mv.detect_sprints(t, fast, mv.MovementConfig()), [])
        long = np.where((t >= 1) & (t < 2.6), 30.0, 8.0)
        self.assertEqual(len(mv.detect_sprints(t, long, mv.MovementConfig())), 1)


class CameraIntegration(unittest.TestCase):
    def motion(self, n, step=3.0):
        offsets = np.column_stack([-step * np.arange(n), np.zeros(n)])
        return cam.CameraMotion(offsets, [cam.REFERENCE] + [cam.OK] * (n - 1), [None] * n, np.zeros(n, int), np.ones(n), np.full(n, 99),
                                np.zeros(n), [dict(id=0, start=0, end=n - 1, started_by="start", calibration_valid=True)])

    def test_stationary_player_under_a_panning_camera_is_stationary_after_compensation(self):
        n = 300
        m = self.motion(n)
        tr = {1: track(np.tile([50.0, 30.0], (n, 1)), offsets=m.offset)}
        compensated = run(tr, n, camera=m)[1][0]
        uncompensated = run(tr, n)[1][0]
        self.assertLessEqual(compensated["distance_m"], 0.5)
        self.assertGreater(uncompensated["distance_m"], 20.0)

    def test_unreliable_camera_frames_and_uncalibrated_segments_are_excluded(self):
        n = 300
        m = self.motion(n, 0.0)
        for f in range(100, 130):
            m.state[f], m.offset[f] = cam.INSUFFICIENT_FEATURES, np.nan
        m.segment[200:] = 1
        res, reason = run({1: track(path([18.0] * n))}, n, camera=m)[1]
        self.assertEqual(reason[100:130].count("camera_unreliable"), 30)
        self.assertEqual(reason[200:].count("segment_not_calibrated"), 100)
        self.assertEqual(res["runs"], 2)


class BallControl(unittest.TestCase):
    def setUp(self):
        self.tl = timeline(100)

    def test_interpolation_is_bounded_by_gap_duration(self):
        frames = np.array([0, 5, 6, 40])
        xy = np.array([[50.0, 30], [51, 30], [51.2, 30], [52, 30]])
        out, source, _ = mv.bounded_ball_track(self.tl, frames, xy)
        self.assertEqual(source[1:5], ["interpolated"] * 4)
        self.assertTrue(np.isnan(out[7:40]).all())
        self.assertEqual(source[40], "observed")

    def test_implausible_ball_jump_is_rejected(self):
        out, source, rejected = mv.bounded_ball_track(self.tl, np.array([0, 1]), np.array([[50.0, 30], [90, 30]]))
        self.assertEqual(rejected, 1)
        self.assertIsNone(source[1])

    def test_interpolation_stops_at_a_camera_cut(self):
        camera = cam.CameraMotion.static(100)
        camera.segment[3:] = 1
        _, source, _ = mv.bounded_ball_track(self.tl, [0, 5], [[50, 30], [51, 30]], camera=camera)
        self.assertEqual(source[1:5], [None] * 4)

    def test_control_has_explicit_unknown_without_carry_forward(self):
        n = 100
        ball = np.full((n, 2), np.nan)
        ball[:50] = [50.0, 30.0]
        near1, near2 = np.tile([50.5, 30.0], (n, 1)), np.tile([50.0, 31.2], (n, 1))
        control, reasons = mv.estimate_ball_control(n, ball, {1: near1, 2: near2}, {1: 1, 2: 2})
        self.assertTrue(np.all(control[:50] == 1))
        self.assertTrue(np.all(control[50:] == 0))
        self.assertEqual(reasons, {"ball_unavailable": 50})
        contested = np.tile([50.0, 30.5], (n, 1))
        control, reasons = mv.estimate_ball_control(n, ball, {1: near1, 2: contested}, {1: 1, 2: 2})
        self.assertEqual(reasons["contested"], 50)
        far, reasons = mv.estimate_ball_control(n, ball, {1: np.tile([80.0, 30.0], (n, 1))}, {1: 1})
        self.assertEqual(reasons["no_trusted_player_in_range"], 50)


class TimelineAndContract(unittest.TestCase):
    def test_timestamps_define_fps_and_flag_irregular_timing(self):
        t = np.arange(100) / 29.97
        tl = mv.Timeline.from_timestamps(t, declared_fps=25.0)
        self.assertAlmostEqual(tl.fps, 29.97, places=3)
        self.assertTrue(any("declared fps" in w for w in tl.warnings))
        t2 = np.delete(t, [30, 31, 32])
        self.assertTrue(mv.Timeline.from_timestamps(t2).irregular)
        with self.assertRaises(ValueError):
            mv.Timeline.from_timestamps([0, 1, 1, 2])

    def test_video_timeline_reads_real_container_timing(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "synthetic.avi")
            w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 29.97, (64, 48))
            if not w.isOpened():
                self.skipTest("no video writer available")
            for i in range(40):
                w.write(np.full((48, 64, 3), i * 5, np.uint8))
            w.release()
            tl = mv.video_timeline(p)
            self.assertEqual(tl.n, 40)
            self.assertAlmostEqual(tl.fps, 29.97, delta=0.1)

    def test_report_supports_every_chart_and_is_strict_json(self):
        n = 300
        tracks = {1: track(path([18.0] * n), team=1, seed=1), 2: track(path([8.0] * n, (30, 40)), team=2, seed=2),
                  3: track(path([25.0] * n, (5, 10)), team=2, seed=3, drop=range(0, 290))}
        ball = dict(frames=np.arange(0, 120), centre_px=to_pixels(path([18.0] * 120)))
        out = rp.analyse_match(timeline(n), tracks, cam.CameraMotion.static(n), {0: CAL}, ball)
        json.dumps(out, allow_nan=False)
        for key in ("player_table", "leaderboards", "speed_distance_scatter", "speed_over_time", "team_comparison", "trajectories",
                    "team_heatmaps", "ball_control", "players", "camera", "timing"):
            self.assertIn(key, out)
        dist = [e["value"] for e in out["leaderboards"]["distance"]]
        self.assertEqual(dist, sorted(dist, reverse=True))
        self.assertEqual(len(out["leaderboards"]["distance"]), 2)
        self.assertIsNone(out["players"]["3"]["total_distance"])
        self.assertEqual(out["players"]["3"]["status"], "insufficient_observation")
        self.assertEqual(out["players"]["1"]["distance_scope"], "observed_valid")
        bc = out["ball_control"]
        self.assertAlmostEqual(bc["team_1"] + bc["team_2"] + bc["unknown"], 100.0, delta=0.2)
        self.assertGreater(bc["unknown"], 50)
        heat = out["team_heatmaps"]
        self.assertEqual((len(heat["team_1"]), len(heat["team_1"][0])), (heat["grid_rows"], heat["grid_cols"]))
        self.assertEqual(len(out["speed_over_time"]["players"]["1"]["t"]), len(out["speed_over_time"]["players"]["1"]["speed_kmh"]))
        self.assertIn("team_1", out["team_comparison"])
        self.assertTrue(out["trajectories"]["players"]["1"]["points"])


if __name__ == "__main__":
    unittest.main()
