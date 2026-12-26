"""Output data contract for the Foulpraisal charts, built only from trusted observations.

Original key names are kept where they exist (players.*.total_distance, avg_speed, max_speed, sprints, ball_control,
trajectories, team_heatmaps). Unavailable values are null, never 0. total_distance is the observed valid distance, not a match total.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import movement as mv

SCHEMA_VERSION = 2
SCOPE = ("Distances and speeds cover observed, trusted samples only. Missing, discontinuous, untrusted or extrapolated portions are excluded "
         "and are not estimated. Ball control is an estimate with an explicit unknown share.")


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _round(v, k=2):
    return None if v is None else round(float(v), k)


def analyse_match(timeline, tracks, camera, calibrations, ball=None, cfg=mv.MovementConfig(), pitch=(105.0, 68.0), speed_sample_s=0.5,
                  cell_size=2.0, samples_out=None):
    """tracks: {id: dict(team, frames, foot_px)}. ball: dict(frames, centre_px) or None. calibrations: {segment_id: Calibration}."""
    n, length, width = timeline.n, *pitch
    frame_seconds = np.diff(np.r_[timeline.t, timeline.duration_s])
    per = {}
    full_xy = {}
    for pid, tr in tracks.items():
        frames = np.asarray(tr["frames"], int)
        feet = np.asarray(tr["foot_px"], float).reshape(-1, 2).copy()
        xy, reason = mv.project_samples(frames, feet, camera, calibrations, cfg.include_extrapolated)
        # A box may keep the tracker alive without identifying whose feet are visible.
        # Split the run here, before smoothing, distances, heatmaps and ball control.
        for field, exclusion in (("shared", "identity_uncertain"), ("contact", "feet_occluded")):
            if tr.get(field) is None:
                continue
            mask = np.asarray(tr[field], dtype=bool)
            xy[mask] = np.nan
            for i in np.flatnonzero(mask):
                # Retain any independent camera or calibration failure.
                reason[i] = reason[i] or exclusion
        # Never make a missing or disputed observation eligible by moving its foot.
        boot_used = np.zeros(len(frames), bool)
        if tr.get("boot_y") is not None:
            boot = np.asarray(tr["boot_y"], float)
            candidates = np.flatnonzero(np.isfinite(boot) & np.isfinite(xy).all(axis=1))
            points = np.column_stack((feet[candidates, 0], boot[candidates]))
            projected, _ = mv.project_samples(frames[candidates], points, camera, calibrations)
            keep = np.isfinite(projected).all(axis=1)
            selected = candidates[keep]
            feet[selected], xy[selected] = points[keep], projected[keep]
            boot_used[selected] = True
        res = mv.analyse_track(timeline.t[frames], xy, cfg, frames=frames, segments=camera.segment[frames])
        if samples_out is not None:
            samples_out[pid] = dict(frames=frames, t=timeline.t[frames], xy=xy, reason=reason, foot_px=feet, boot_used=boot_used,
                                    speed_kmh=res["speed_kmh"],
                                    cumulative_distance_m=res["cumulative_distance_m"], movement_reason=res["movement_reason"], run_id=res["run_id"])
        miss = Counter(r for r in reason if r) + Counter(res["missing"])
        full = np.full((n, 2), np.nan)
        full[frames] = xy
        full_xy[pid] = full
        per[pid] = dict(team=int(tr.get("team", 0)), frames=frames, xy=xy, res=res, missing=miss, detections=len(frames))
    clip = timeline.duration_s
    rows = []
    for pid, p in sorted(per.items(), key=lambda kv: str(kv[0])):
        r = p["res"]
        rows.append(dict(player_id=str(pid), team=p["team"], status=r["status"], detections=p["detections"], used_samples=r["used_samples"],
                         visible_seconds=_round(frame_seconds[p["frames"]].sum()), first_frame=int(p["frames"][0]) if len(p["frames"]) else None,
                         observed_seconds=_round(r["observed_seconds"]), coverage_of_clip=_round(r["observed_seconds"] / clip, 3),
                         observed_distance_m=_round(r["distance_m"]), avg_speed_kmh=_round(r["avg_speed_kmh"]),
                         max_speed_kmh=_round(r["max_speed_kmh"]), sprints=r["sprints"], runs=r["runs"],
                         discontinuities=r["discontinuities"], rejected_steps=r["rejected_steps"], missing_by_reason=dict(p["missing"]),
                         distance_scope="observed_valid"))
    measured = [r for r in rows if r["status"] == "measured"]

    def board(key):
        return [dict(player_id=r["player_id"], team=r["team"], value=r[key]) for r in sorted(measured, key=lambda r: -(r[key] or 0)) if r[key] is not None]

    players = {r["player_id"]: dict(r, total_distance=r["observed_distance_m"], avg_speed=r["avg_speed_kmh"], max_speed=r["max_speed_kmh"])
               for r in rows}
    teams = {}
    for team in (1, 2):
        mem = [r for r in measured if r["team"] == team]
        teams[f"team_{team}"] = dict(
            players_total=sum(1 for r in rows if r["team"] == team), players_measured=len(mem),
            observed_distance_m=_round(sum(r["observed_distance_m"] for r in mem)) if mem else None,
            mean_observed_distance_m=_round(np.mean([r["observed_distance_m"] for r in mem])) if mem else None,
            mean_avg_speed_kmh=_round(np.mean([r["avg_speed_kmh"] for r in mem])) if mem else None,
            max_speed_kmh=_round(max(r["max_speed_kmh"] for r in mem if r["max_speed_kmh"] is not None)) if any(
                r["max_speed_kmh"] is not None for r in mem) else None,
            sprints=sum(r["sprints"] for r in mem) if mem else None, observed_seconds=_round(sum(r["observed_seconds"] for r in mem)) if mem else None)
    grid_t = np.arange(0.0, clip, speed_sample_s)
    speed_players = {}
    for pid, p in per.items():
        if p["res"]["status"] != "measured":
            continue
        t_obs, sp = timeline.t[p["frames"]], p["res"]["speed_kmh"]
        values = []
        for g in grid_t:
            j = int(np.argmin(np.abs(t_obs - g)))
            values.append(_round(sp[j], 1) if abs(t_obs[j] - g) <= speed_sample_s / 2 and np.isfinite(sp[j]) else None)
        speed_players[str(pid)] = dict(team=p["team"], t=_round_list(grid_t), speed_kmh=values)
    team_series = {}
    for team in (1, 2):
        cols = [np.array([np.nan if v is None else v for v in s["speed_kmh"]]) for s in speed_players.values() if s["team"] == team]
        if cols:
            stack = np.vstack(cols)
            count = np.isfinite(stack).sum(0)
            mean = np.where(count > 0, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan)
            team_series[f"team_{team}"] = dict(mean_speed_kmh=[None if not np.isfinite(v) else round(float(v), 1) for v in mean],
                                               players_contributing=count.tolist())
    step = max(1, round(timeline.fps * 0.2))
    trails = {}
    for pid, p in per.items():
        pts = [dict(frame=int(f), t=round(float(timeline.t[f]), 3), x=round(float(x), 2), y=round(float(y), 2))
               for f, (x, y) in zip(p["frames"], p["xy"]) if np.isfinite(x) and f % step == 0]
        if pts:
            trails[str(pid)] = dict(team=p["team"], points=pts)
    cols, rows_n = math.ceil(length / cell_size), math.ceil(width / cell_size)
    grids = {1: np.zeros((rows_n, cols)), 2: np.zeros((rows_n, cols))}
    for p in per.values():
        if p["team"] in grids:
            for x, y in p["xy"][np.isfinite(p["xy"]).all(1)]:
                if 0 <= x <= length and 0 <= y <= width:
                    grids[p["team"]][min(int(y / cell_size), rows_n - 1), min(int(x / cell_size), cols - 1)] += 1
    heat = dict(cell_size=cell_size, grid_rows=rows_n, grid_cols=cols, basis="trusted observed samples", normalisation="per-team maximum cell")
    for team, g in grids.items():
        heat[f"team_{team}"] = [[round(float(v), 3) for v in row] for row in (g / g.max() if g.max() > 0 else g)]
    if ball is not None:
        bf = np.asarray(ball["frames"], int)
        bxy, _ = mv.project_samples(bf, ball["centre_px"], camera, calibrations, cfg.include_extrapolated)
        ball_xy, source, rejected = mv.bounded_ball_track(timeline, bf, bxy, cfg, camera=camera)
        control, reasons = mv.estimate_ball_control(n, ball_xy, full_xy, {pid: p["team"] for pid, p in per.items()}, cfg)
        ball_report = dict(team_1=_round(100 * (control == 1).mean(), 1), team_2=_round(100 * (control == 2).mean(), 1),
                           unknown=_round(100 * (control == 0).mean(), 1), basis="estimate from trusted foot-to-ball distance, no carry-forward",
                           unknown_reasons=reasons, ball_frames_observed=source.count("observed"), ball_frames_interpolated=source.count("interpolated"),
                           ball_observations_rejected=rejected)
    else:
        ball_report = dict(team_1=None, team_2=None, unknown=100.0, basis="no ball observations", unknown_reasons={"ball_unavailable": n})
    segs = [dict(s, calibrated=s["id"] in calibrations) for s in camera.segments]
    return _clean(dict(
        schema_version=SCHEMA_VERSION, scope=SCOPE, frame_count=n, has_movement_data=bool(measured), pitch=[length, width],
        movement_limits=dict(estimator=mv.ESTIMATOR, speed_window_s=cfg.window_s,
                             distance_step_s=cfg.distance_step_s, stationary_kmh=cfg.stationary_kmh,
                             min_observed_s=cfg.min_observed_s, max_speed_kmh=cfg.max_speed_kmh),
        timing=dict(fps=timeline.fps, duration_s=clip, irregular=timeline.irregular, warnings=list(timeline.warnings)),
        camera=dict(state_counts=camera.state_counts(), segments=segs, usable_fraction=float(camera.usable.mean())),
        trusted_projection=dict(include_extrapolated=cfg.include_extrapolated),
        players=players, player_table=rows,
        leaderboards=dict(distance=board("observed_distance_m"), speed=board("max_speed_kmh"), sprints=board("sprints")),
        speed_distance_scatter=[dict(player_id=r["player_id"], team=r["team"], observed_distance_m=r["observed_distance_m"],
                                     max_speed_kmh=r["max_speed_kmh"], avg_speed_kmh=r["avg_speed_kmh"]) for r in measured],
        speed_over_time=dict(sample_interval_s=speed_sample_s, players=speed_players, teams=team_series),
        team_comparison=teams, trajectories=dict(sample_interval=step, players=trails), team_heatmaps=heat, ball_control=ball_report))


def _round_list(a):
    return [round(float(v), 3) for v in a]
