"""Movement statistics from projected pitch positions and real timestamps.

Every statistic is computed from observed, trusted samples only. Distances are observed valid distances: gaps, discontinuities and
untrusted projections contribute nothing, and nothing is extrapolated across them. A measured zero is 0.0. An unavailable measurement is None.
Positions are fitted with a local linear regression over a time window, which is unbiased for constant velocity (including at run edges)
and averages out detection jitter that would otherwise inflate path length.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .calibration import EXTRAPOLATED, OK


@dataclass(frozen=True)
class MovementConfig:
    max_speed_kmh: float = 43.0
    window_s: float = 1.0                # local regression window for position and speed
    distance_step_s: float = 0.5
    max_gap_s: float = 0.5
    min_run_s: float = 1.0
    outlier_m: float = 2.0               # distance from the local median above which a sample is rejected
    jump_tolerance_m: float = 0.5
    stationary_kmh: float = 1.0          # step speeds below this are indistinguishable from detection noise
    min_observed_s: float = 2.0
    sprint_start_kmh: float = 21.0
    sprint_end_kmh: float = 17.0
    min_sprint_s: float = 1.0
    include_extrapolated: bool = False
    ball_max_gap_s: float = 0.4
    ball_max_speed_ms: float = 40.0
    control_radius_m: float = 2.0
    contested_margin_m: float = 0.3

    @property
    def max_speed_ms(self):
        return self.max_speed_kmh / 3.6


@dataclass(frozen=True)
class Timeline:
    t: np.ndarray
    fps: float
    irregular: bool
    warnings: tuple

    @property
    def n(self):
        return len(self.t)

    @property
    def duration_s(self):
        return float(self.t[-1] - self.t[0] + 1.0 / self.fps)

    @staticmethod
    def from_fps(fps, n):
        if not fps > 0:
            raise ValueError("fps must be positive")
        return Timeline(np.arange(n) / fps, float(fps), False, ())

    @staticmethod
    def from_timestamps(timestamps, declared_fps=None):
        t = np.asarray(timestamps, float)
        if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("timestamps must be finite and strictly increasing")
        dt = np.diff(t)
        fps, warnings = float(1.0 / np.median(dt)), []
        irregular = bool(dt.max() > 1.5 * np.median(dt) or dt.min() < 0.5 * np.median(dt))
        if irregular:
            warnings.append("irregular frame intervals: variable frame rate or dropped frames; timestamps are used, not frame index / fps")
        if declared_fps and abs(declared_fps - fps) / fps > 0.02:
            warnings.append(f"declared fps {declared_fps:.3f} differs from timestamp fps {fps:.3f}")
        return Timeline(t - t[0], fps, irregular, tuple(warnings))


def video_timeline(path, control=None):
    """Container fps and per-frame presentation times. Reads timing only; use on footage that is authorised for processing."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    declared, times = cap.get(cv2.CAP_PROP_FPS), []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if control else 0
        while cap.grab():
            if control:
                control.check()
                if len(times) % 120 == 0:
                    control.report("timeline", len(times), total)
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    if control:
        control.report("timeline", len(times), total)
    return Timeline.from_timestamps(times, declared_fps=declared)


def project_samples(frames, foot_px, camera, calibrations, include_extrapolated=False):
    """Project foot points to pitch metres. Returns xy (NaN where untrusted) and a reason per sample (None when trusted)."""
    frames = np.asarray(frames, int)
    foot = np.asarray(foot_px, float).reshape(-1, 2)
    xy, reason = np.full((len(frames), 2), np.nan), [None] * len(frames)
    usable = camera.usable
    by_segment = {}
    for i, (f, p) in enumerate(zip(frames, foot)):
        if not np.isfinite(p).all():
            reason[i] = "no_foot_point"
        elif not usable[f]:
            reason[i] = "camera_unreliable"
        elif camera.segment[f] not in calibrations:
            reason[i] = "segment_not_calibrated"
        else:
            by_segment.setdefault(int(camera.segment[f]), []).append(i)
    for seg, ids in by_segment.items():
        ids = np.array(ids)
        proj = calibrations[seg].project(camera.map_to_reference(frames[ids], foot[ids]))
        for j, i in enumerate(ids):
            if proj.status[j] == OK or (proj.status[j] == EXTRAPOLATED and include_extrapolated):
                xy[i] = (proj.x[j], proj.y[j])
            else:
                reason[i] = proj.status[j]
    return xy, reason


def _local_fit(t, xy, half):
    n = len(t)
    pos, vel, full = np.empty((n, 2)), np.full((n, 2), np.nan), np.zeros(n, bool)
    for i in range(n):
        sel = np.abs(t - t[i]) <= half
        tt, p = t[sel] - t[i], xy[sel]
        tc = tt - tt.mean()
        if sel.sum() < 5 or np.ptp(tt) < 0.5 * half:
            pos[i] = p.mean(0)
            continue
        slope = tc @ (p - p.mean(0)) / (tc @ tc)
        pos[i], vel[i], full[i] = p.mean(0) - slope * tt.mean(), slope, np.ptp(tt) >= 1.8 * half
    vel[~full] = np.nan
    return pos, vel


def detect_sprints(t, speed_kmh, cfg):
    """Schmitt trigger on speed. An event needs min_sprint_s between entry and the last sample still above the exit threshold."""
    events, start, last, peak = [], None, None, 0.0

    def close():
        nonlocal start
        if start is not None and last - start >= cfg.min_sprint_s:
            events.append(dict(start_s=float(start), end_s=float(last), duration_s=float(last - start), peak_kmh=float(peak)))
        start = None

    for i, (ti, v) in enumerate(zip(t, speed_kmh)):
        if start is not None and (not np.isfinite(v) or ti - t[i - 1] > cfg.max_gap_s):
            close()
        if not np.isfinite(v):
            continue
        if start is None:
            if v >= cfg.sprint_start_kmh:
                start, last, peak = ti, ti, v
        elif v >= cfg.sprint_end_kmh:
            last, peak = ti, max(peak, v)
        else:
            close()
    close()
    return events


def analyse_track(t, xy, cfg=MovementConfig(), *, frames=None, segments=None):
    """Fit only consecutive observations in one camera shot. Times remain in seconds."""
    t, xy = np.asarray(t, float), np.asarray(xy, float)
    frames = np.arange(len(t)) if frames is None else np.asarray(frames)
    segments = np.zeros(len(t), int) if segments is None else np.asarray(segments)
    missing = Counter()
    reasons = np.full(len(t), None, dtype=object)
    run_ids = np.zeros(len(t), int)
    idx = np.flatnonzero(np.isfinite(xy).all(1) & np.isfinite(t))
    dt = np.diff(t[idx])
    split = ((np.diff(idx) != 1) | (np.diff(frames[idx]) != 1) | (np.diff(segments[idx]) != 0)
             | (dt <= 0) | (dt > cfg.max_gap_s))
    runs, discontinuities = [], 0
    for block in np.split(idx, np.flatnonzero(split) + 1):
        kept = []
        for k, i in enumerate(block):
            local = np.median(xy[block[max(0, k - 5):k + 6]], axis=0)
            if np.linalg.norm(xy[i] - local) > cfg.outlier_m:
                missing["implausible_displacement"] += 1
                reasons[i] = "implausible_displacement"
            else:
                kept.append(i)
        if not kept:
            continue
        jumps = np.linalg.norm(np.diff(xy[kept], axis=0), axis=1) > cfg.max_speed_ms * np.diff(t[kept]) + cfg.jump_tolerance_m
        discontinuities += int(jumps.sum())
        runs.extend(np.split(kept, np.flatnonzero(jumps | (np.diff(kept) != 1)) + 1))
    speed, distance, observed, used, rejected_steps, used_runs = np.full(len(t), np.nan), 0.0, 0.0, 0, 0, 0
    cumulative = np.full(len(t), np.nan)
    for run in runs:
        ii = np.array(run)
        tr = t[ii]
        if tr[-1] - tr[0] < cfg.min_run_s:
            missing["short_run"] += len(ii)
            reasons[ii] = "short_run"
            continue
        pos, vel = _local_fit(tr, xy[ii], cfg.window_s / 2)
        sp = np.linalg.norm(vel, axis=1) * 3.6
        too_fast = sp > cfg.max_speed_kmh
        sp[too_fast] = np.nan
        grid = np.arange(tr[0], tr[-1], cfg.distance_step_s)
        grid = np.append(grid[:-1], tr[-1]) if tr[-1] - grid[-1] < 0.5 * cfg.distance_step_s and len(grid) > 1 else np.append(grid, tr[-1])
        P = np.c_[np.interp(grid, tr, pos[:, 0]), np.interp(grid, tr, pos[:, 1])]
        steps, dts = np.linalg.norm(np.diff(P, axis=0), axis=1), np.diff(grid)
        v = steps / dts * 3.6
        valid = v <= cfg.max_speed_kmh
        rejected_steps += int((~valid).sum())
        # A stationary interval adds time but no distance. A rejected one adds neither.
        increments = np.where(valid & (v >= cfg.stationary_kmh), steps, 0.0)
        step = np.searchsorted(grid[1:-1], tr, side="right")
        accepted = valid[step]
        if not accepted.all():
            missing["rejected_speed"] += int((~accepted).sum())
            reasons[ii[~accepted]] = "rejected_speed"
        if not valid.any():
            continue
        speed[ii[accepted]] = sp[accepted]
        run_ids[ii[accepted]] = used_runs + 1
        reasons[ii[accepted & ~np.isfinite(sp)]] = "speed_window"
        reasons[ii[accepted & too_fast]] = "speed_limit"
        cumulative[ii[accepted]] = distance + np.interp(tr[accepted], grid, np.r_[0.0, np.cumsum(increments)])
        distance += float(increments.sum())
        observed += float(dts[valid].sum())
        used += int(accepted.sum())
        used_runs += 1
    measured = observed > 0 and observed + 1e-9 >= cfg.min_observed_s
    if not measured:
        reasons[run_ids > 0] = "insufficient_observation"
        speed.fill(np.nan)
        cumulative.fill(np.nan)
    sprint_events = detect_sprints(t, speed, cfg)
    finite = speed[np.isfinite(speed)]
    return dict(status="measured" if measured else "insufficient_observation", observed_seconds=observed, used_samples=used,
                runs=used_runs, discontinuities=discontinuities, rejected_steps=rejected_steps, missing=dict(missing),
                distance_m=distance if measured else None,
                avg_speed_kmh=distance / observed * 3.6 if measured else None,
                max_speed_kmh=float(finite.max()) if measured and len(finite) else None,
                sprints=len(sprint_events) if measured else None, sprint_events=sprint_events if measured else [], speed_kmh=speed,
                cumulative_distance_m=cumulative, movement_reason=reasons, run_id=run_ids)


def bounded_ball_track(timeline, frames, xy, cfg=MovementConfig(), *, camera=None):
    """Full-timeline ball positions. Gaps are interpolated only when short and physically plausible. Returns xy and a source per frame."""
    out, source = np.full((timeline.n, 2), np.nan), [None] * timeline.n
    usable = None if camera is None else camera.usable
    last, rejected = None, 0
    for f, p in zip(np.asarray(frames, int), np.asarray(xy, float)):
        if not np.isfinite(p).all():
            last = None
            continue
        if last is not None and camera is not None and (camera.segment[f] != camera.segment[last]
                                                       or not usable[last + 1:f].all()):
            last = None
        if last is not None:
            dt = timeline.t[f] - timeline.t[last]
            if np.linalg.norm(p - out[last]) > cfg.ball_max_speed_ms * dt + cfg.jump_tolerance_m:
                rejected += 1
                continue
            if f - last > 1 and dt <= cfg.ball_max_gap_s:
                w = (timeline.t[last + 1:f] - timeline.t[last]) / dt
                out[last + 1:f] = out[last] + w[:, None] * (p - out[last])
                source[last + 1:f] = ["interpolated"] * (f - last - 1)
        out[f], source[f], last = p, "observed", f
    return out, source, rejected


def estimate_ball_control(n, ball_xy, player_xy_by_id, team_by_id, cfg=MovementConfig()):
    """Per frame 1, 2 or 0 (unknown) with the reason for every unknown. No carry-forward from earlier frames."""
    control, reasons = np.zeros(n, int), Counter()
    ids = list(player_xy_by_id)
    for f in range(n):
        if not np.isfinite(ball_xy[f]).all():
            reasons["ball_unavailable"] += 1
            continue
        cand = [(np.linalg.norm(player_xy_by_id[i][f] - ball_xy[f]), team_by_id[i]) for i in ids if np.isfinite(player_xy_by_id[i][f]).all()]
        cand = sorted(c for c in cand if c[0] <= cfg.control_radius_m)
        if not cand:
            reasons["no_trusted_player_in_range"] += 1
        elif cand[0][1] not in (1, 2):
            reasons["team_unknown"] += 1
        elif any(c[1] != cand[0][1] and c[0] - cand[0][0] < cfg.contested_margin_m for c in cand[1:]):
            reasons["contested"] += 1
        else:
            control[f] = cand[0][1]
    return control, dict(reasons)
