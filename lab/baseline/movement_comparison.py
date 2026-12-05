"""Original versus corrected movement and camera outputs on synthetic ground truth.

Requires FOULPRAISAL_ORIGINAL_AI. The original modules are imported in place and never modified.
Synthetic inputs only: results show the behaviour of the two implementations under controlled conditions, not accuracy on footage.
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path[:0] = [str(HERE), str(LAB), str(LAB / "tests")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import synthetic_check as sc  # noqa: E402  (sets the original module paths)
from service.pipeline import camera as cam  # noqa: E402
from service.pipeline import movement as mv  # noqa: E402
from test_movement import CAL, FPS, path, run, track  # noqa: E402

RESULTS = HERE / "results"
N = 300


def original_summary(tracks_px, n, fps, camera_delta=None):
    import track_video
    from camera_movement_estimator import CameraMovementEstimator
    from speed_and_distance_estimator import SpeedAndDistance_Estimator
    from view_transformer import ViewTransformer
    vt = ViewTransformer(sc.PIXEL_CORNERS[[3, 0, 1, 2]], sc.W, sc.L)
    tracks = {"players": [{} for _ in range(n)], "referees": [{} for _ in range(n)], "ball": [{} for _ in range(n)]}
    for pid, tr in tracks_px.items():
        for f, p in zip(tr["frames"], tr["foot_px"]):
            tracks["players"][f][pid] = dict(bbox=[0, 0, 1, 1], team=tr["team"], position=tuple(p), position_adjusted=tuple(p))
    if camera_delta is not None:
        CameraMovementEstimator.add_adjust_positions_to_tracks(CameraMovementEstimator.__new__(CameraMovementEstimator), tracks, camera_delta)
    vt.add_transformed_position_to_tracks(tracks)
    SpeedAndDistance_Estimator(frame_rate=fps).add_speed_and_distance_to_tracks(tracks)
    return track_video._build_summary(tracks, np.zeros(n, int), n, has_movement_data=True, view_transformer=vt, fps=fps)["players"]


def corrected(tracks_px, n, camera=None):
    out = run(tracks_px, n, camera=camera)
    return {pid: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                  if k in ("status", "distance_m", "avg_speed_kmh", "max_speed_kmh", "sprints", "observed_seconds", "runs", "discontinuities")}
            for pid, (r, _) in out.items()}


def kmh(seconds, v):
    return [v] * int(seconds * FPS)


def trajectory_scenarios():
    steady = {1: track(path([18.0] * N), seed=1), 2: track(path([25.2] * N, (5, 40)), seed=2),
              3: track(np.tile([50.0, 30.0], (N, 1)), seed=3)}
    gap = {1: track(path([18.0] * N), drop=range(100, 200), seed=4)}
    sprint_profile = kmh(4, 10) + kmh(3, 26) + kmh(4, 10)
    spike_profile = kmh(4, 10) + kmh(0.3, 34) + kmh(4, 10)
    sprint = {1: track(path(sprint_profile), seed=5), 2: track(path(spike_profile), seed=6)}
    jump = path([18.0] * 150)
    glitch = path([18.0] * N)
    glitch[120] += [0, 25]
    disc = {1: track(np.vstack([jump, path([18.0] * 150, (10.0, 55.0))]), seed=7), 2: track(glitch, seed=8)}
    d = (N - 1) / FPS
    runs = [
        ("steady_speeds_and_stationary_player_29.97fps", steady, N, dict(
            p1=dict(distance_m=5.0 * d, speed_kmh=18.0), p2=dict(distance_m=7.0 * d, speed_kmh=25.2), p3=dict(distance_m=0.0, speed_kmh=0.0))),
        ("missing_observations_frames_100_to_199", gap, N, dict(
            p1=dict(observed_distance_m=5.0 * 2 * 99 / FPS, full_match_distance_m=5.0 * d,
                    note="only the observed portions can be measured"))),
        ("sprint_duration", sprint, len(sprint_profile), dict(
            p1=dict(sprints=1, distance_m=sum(sprint_profile[1:]) / 3.6 / FPS, note="3 s at 26 km/h"),
            p2=dict(sprints=0, distance_m=sum(spike_profile[1:]) / 3.6 / FPS, note="0.3 s spike at 34 km/h"))),
        ("track_discontinuity_and_single_frame_glitch", disc, N, dict(
            p1=dict(observed_distance_m=5.0 * 2 * 149 / FPS, note="jump of 45 m between two halves at frame 150"),
            p2=dict(distance_m=5.0 * d, note="one sample displaced 25 m"))),
    ]
    out = {}
    for name, tracks, n, truth in runs:
        out[name] = dict(truth=truth, original_with_correct_fps=original_summary(tracks, n, FPS), corrected=corrected(tracks, n))
    return out


def pan_frames(step, n, canvas):
    for i in range(n):
        yield np.ascontiguousarray(canvas[:, i * step:i * step + 1920])


def camera_scenarios():
    rng = np.random.default_rng(2)
    canvas = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920 + 1000, 3), dtype=np.uint8), (0, 0), 2.0)
    n, out = 120, {}
    base = np.array([[1700.0, 800.0], [1500.0, 800.0], [1300.0, 800.0]])
    for step in (3, 8):
        truth_offset = np.column_stack([-step * np.arange(n), np.zeros(n)])
        tracks = {i + 1: dict(team=1, frames=np.arange(n), foot_px=base[i] + truth_offset + np.random.default_rng(i).normal(scale=0.5, size=(n, 2)))
                  for i in range(3)}
        original_movement = [[0, 0]] + [list(m) for m in __import__("camera_movement_estimator").CameraMovementEstimator(
            next(pan_frames(step, 1, canvas))).get_camera_movement(list(pan_frames(step, n, canvas)))[1:]]
        t0 = time.perf_counter()
        motion = cam.estimate_camera_motion(pan_frames(step, n, canvas))
        ms = (time.perf_counter() - t0) / n * 1000
        err = np.abs(motion.offset - truth_offset)
        out[f"stationary_players_under_{step}px_per_frame_pan"] = dict(
            truth=dict(distance_m=0.0, speed_kmh=0.0, total_offset_px=float(truth_offset[-1, 0])),
            original=dict(camera_total_dx_px=float(np.sum(np.array(original_movement)[:, 0])),
                          players=original_summary(tracks, n, FPS, camera_delta=original_movement)),
            corrected=dict(camera_final_offset_px=round(float(motion.offset[-1, 0]), 3), max_offset_error_px=round(float(err.max()), 3),
                           state_counts=motion.state_counts(), ms_per_frame_1080p=round(ms, 1), players=corrected(tracks, n, motion)))
        del original_movement
    return out


def main():
    report = dict(scope="Synthetic ground truth. Not footage and not accuracy.", fps_used=FPS,
                  analytics_24fps_assumption_speed_error_pct=round((24.0 / FPS - 1) * 100, 1),
                  trajectories=trajectory_scenarios(), camera=camera_scenarios(),
                  limitations=[
                      "Camera model is translation only. A true pan-tilt-zoom camera produces perspective-dependent image motion; the per-frame misfit "
                      "test then suspends measurement rather than correcting it.",
                      "Chained pairwise offsets accumulate drift. The reported uncertainty assumes independent errors and a 0.02 px per-step floor; "
                      "systematic bias is not modelled.",
                      "A segment after a cut, zoom or unrecoverable loss is not calibrated and is excluded until a calibration for it is supplied. "
                      "Re-registration to the reference view is not attempted.",
                      "Geometry alone cannot detect every incorrect pairing of image and pitch points; a mutually consistent mislabelling fits perfectly.",
                      "Foot points are projected as ground contact. Ball positions are projected the same way, so an airborne ball is displaced.",
                      "Smoothing window, step, noise floor and sprint thresholds are configuration choices, not validated on footage.",
                      "Synthetic noise is Gaussian and independent; real detection jitter is correlated and bounding-box dependent.",
                      "Ball control is an estimate from trusted foot-to-ball distance and excludes unseen players; unknown is reported explicitly.",
                      "Timing relies on supplied timestamps. video_timeline was tested on a synthetic container only; no footage was processed."])
    (RESULTS / "movement-before-after.json").write_text(json.dumps(report, indent=1, default=float))
    for name, row in report["trajectories"].items():
        print(name)
        print("  original:", {k: {m: v[m] for m in ("total_distance", "avg_speed", "max_speed", "sprints") if m in v} for k, v in row["original_with_correct_fps"].items()})
        print("  corrected:", row["corrected"])
    for name, row in report["camera"].items():
        print(name, "orig dx", row["original"]["camera_total_dx_px"], {k: (v["total_distance"], v["max_speed"]) for k, v in row["original"]["players"].items()})
        print("  corrected", row["corrected"]["max_offset_error_px"], row["corrected"]["players"])


if __name__ == "__main__":
    main()
