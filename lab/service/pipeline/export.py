"""JSON and CSV export of the pipeline's raw and derived records, and browser-compatible annotated video (H.264, yuv420p, faststart)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import tempfile
import threading
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

TEAM_COLOURS = {0: (160, 160, 160), 1: (255, 140, 40), 2: (60, 60, 230)}
REFEREE_COLOUR = (0, 220, 220)


def _csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow(["" if v is None else v for v in row])


def _clean_json(obj):
    return json.loads(json.dumps(obj, default=float), parse_constant=lambda c: None)


def _frame_csvs(out, teams, samples, raw_dir):
    raw = raw_dir / "frames.jsonl"
    pointer = Counter()
    with (out / "detections.csv").open("w", newline="", encoding="utf-8") as fd, (out / "tracks.csv").open("w", newline="", encoding="utf-8") as ft, \
            (out / "camera.csv").open("w", newline="", encoding="utf-8") as fc:
        wd, wt, wc = csv.writer(fd), csv.writer(ft), csv.writer(fc)
        wd.writerow(["frame", "t", "class", "confidence", "x1", "y1", "x2", "y2"])
        wt.writerow(["frame", "t", "track_id", "class", "team", "confidence", "iou_with_detection", "x1", "y1", "x2", "y2", "appearance_cosine",
                     "pitch_x_m", "pitch_y_m", "projection_status"])
        wc.writerow(["frame", "t", "offset_x_px", "offset_y_px", "state", "event", "segment", "confidence", "inliers", "uncertainty_px", "width", "height"])
        with raw.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                c = r["camera"]
                wc.writerow([r["frame"], r["t"], *["" if v is None else v for v in c["offset"]], c["state"], c["event"] or "", c["segment"],
                             "" if c["confidence"] is None else c["confidence"], c["inliers"], "" if c["uncertainty_px"] is None else c["uncertainty_px"],
                             r["width"], r["height"]])
                for d in r["detections"]:
                    wd.writerow([r["frame"], r["t"], d["cls"], d["conf"], *d["xyxy"]])
                for t in r["tracks"]:
                    tid, s = t["track_id"], samples.get(t["track_id"])
                    x = y = None
                    status = "not_a_tracked_person"
                    if s is not None:
                        p = pointer[tid]
                        pointer[tid] += 1
                        if np.isfinite(s["xy"][p]).all():
                            x, y, status = round(float(s["xy"][p][0]), 3), round(float(s["xy"][p][1]), 3), "trusted"
                        else:
                            status = s["reason"][p] or "untrusted"
                    wt.writerow([r["frame"], r["t"], tid, teams.get(str(tid), {}).get("cls", t["frame_class"]), teams.get(str(tid), {}).get("team", 0),
                                 "" if t["conf"] is None else t["conf"], "" if t["iou"] is None else t["iou"], *t["xyxy"],
                                 "" if t["appearance_cosine"] is None else t["appearance_cosine"], "" if x is None else x, "" if y is None else y, status])


def write_all(out, report, raw, samples, jersey, *, raw_dir=None):
    out = Path(out)
    raw_dir = raw_dir or out / "raw"
    teams = json.loads((raw_dir / "teams.json").read_text())
    _frame_csvs(out, teams, samples, raw_dir)
    _csv(out / "movement_observations.csv", ["track_id", "frame", "t", "pitch_x_m", "pitch_y_m", "speed_kmh", "cumulative_distance_m"],
         ((pid, int(f), round(float(t), 4), round(float(x), 3), round(float(y), 3), None if not np.isfinite(v) else round(float(v), 2),
           None if not np.isfinite(d) else round(float(d), 2))
          for pid, s in samples.items() for f, t, (x, y), v, d in zip(s["frames"], s["t"], s["xy"], s["speed_kmh"], s["cumulative_distance_m"]) if np.isfinite(x)))
    cols = ["player_id", "team", "status", "detections", "used_samples", "observed_seconds", "coverage_of_clip", "observed_distance_m", "avg_speed_kmh",
            "max_speed_kmh", "sprints", "runs", "discontinuities", "rejected_steps", "distance_scope"]
    _csv(out / "players.csv", cols + ["jersey_status", "jersey_number", "jersey_candidate", "jersey_confidence", "missing_by_reason"],
         ([r[c] for c in cols] + [(r.get("jersey_advisory") or {}).get(k) for k in ("status", "number", "candidate_number", "confidence")] +
          [json.dumps(r["missing_by_reason"], sort_keys=True)] for r in (report["players"][k] for k in report["players"])))
    tc = report["team_comparison"]
    keys = sorted({k for v in tc.values() for k in v})
    _csv(out / "teams.csv", ["team", *keys], ([t, *[v.get(k) for k in keys]] for t, v in tc.items()))
    _csv(out / "team_assignments.csv", ["track_id", "class", "team", "status", "colour_margin", "colour_samples"],
         ([k, v["cls"], v["team"], v["status"], v["margin"], v["colour_samples"]] for k, v in teams.items()))
    _csv(out / "trajectories.csv", ["track_id", "team", "frame", "t", "pitch_x_m", "pitch_y_m"],
         ([pid, tr["team"], p["frame"], p["t"], p["x"], p["y"]] for pid, tr in report["trajectories"]["players"].items() for p in tr["points"]))
    for team in ("team_1", "team_2"):
        _csv(out / f"heatmap_{team}.csv", [f"col_{i}" for i in range(report["team_heatmaps"]["grid_cols"])], report["team_heatmaps"][team])
    bc = report["ball_control"]
    _csv(out / "ball_control.csv", ["team_1_pct", "team_2_pct", "unknown_pct", "basis", "unknown_reasons"],
         [[bc["team_1"], bc["team_2"], bc["unknown"], bc["basis"], json.dumps(bc["unknown_reasons"], sort_keys=True)]])
    rows = []
    for tid, t in ((jersey or {}).get("tracks") or {}).items():
        for arm, r in t["arms"].items():
            top = r.get("top_k") or []
            rows.append([tid, t["class_"], arm, r.get("status"), r.get("number"), r.get("candidate_number"), r.get("confidence"), r.get("frames_used"),
                         r.get("mode"), ";".join(f"{e['number']}:{e['probability']:.4f}" for e in top)])
    _csv(out / "jersey_advisory.csv", ["track_id", "class", "frame_budget", "status", "number", "candidate_number", "confidence", "frames_used", "mode", "top_k"], rows)
    report = dict(report, schema="foulpraisal-lab-output/1", files=sorted(p.name for p in out.glob("*.csv")))
    (out / "report.json").write_text(json.dumps(_clean_json(report), indent=1, allow_nan=False))


def write_manifest_hashes(out, staged=None):
    out = Path(out)
    files = {p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.is_file()}
    if staged:
        files.update({p.name: p for p in staged.iterdir() if p.is_file()})
    sums = {}
    for name, p in sorted(files.items()):
        if name == "checksums.json" or name.endswith((".tmp", ".partial.mp4")):
            continue
        with p.open("rb") as f:
            sums[name] = hashlib.file_digest(f, "sha256").hexdigest()
    tmp = (staged or out) / "checksums.tmp"
    tmp.write_text(json.dumps(sums, indent=1))
    os.replace(tmp, (staged or out) / "checksums.json")


publication_lock = threading.RLock()


@contextmanager
def revision(out):
    """Build in a sibling directory. Publish the checksums last and roll back a failed replacement."""
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        stage = Path(directory)
        yield stage
        write_manifest_hashes(out, stage)
        files = sorted(stage.iterdir(), key=lambda p: p.name == "checksums.json")
        backup = stage / "backup"
        backup.mkdir()
        with publication_lock:
            changed = []
            try:
                for source in files:
                    target = out / source.name
                    previous = backup / source.name
                    if target.exists():
                        os.replace(target, previous)
                    changed.append((target, previous))
                    os.replace(source, target)
            except BaseException:
                for target, previous in reversed(changed):
                    if previous.exists():
                        os.replace(previous, target)
                    else:
                        target.unlink(missing_ok=True)
                raise


def _outlined(frame, text, org, scale=0.5):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _motion_table(out):
    """{(track_id, frame): (speed km/h or None, cumulative distance m or None)} from the trusted observations of this analysis."""
    path = Path(out) / "movement_observations.csv"
    table = {}
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                table[(int(r["track_id"]), int(r["frame"]))] = (float(r["speed_kmh"]) if r["speed_kmh"] else None,
                                                                 float(r["cumulative_distance_m"]) if r.get("cumulative_distance_m") else None)
    return table


def annotated_video(video, out, raw, timeline, jersey, report, layers=("boxes", "ids", "teams", "jersey", "camera", "pitch", "motion"), control=None, calibrations=None, *, target_dir=None):
    """Layers: boxes, ids, teams, jersey, camera, projection, pitch, motion. Written to a partial file and renamed on success.

    motion writes each player's speed (km/h) and distance observed so far (m) under the feet, as the original application does. The values
    are the camera-compensated, calibrated measurements of the report; N/A where a player has none at that moment. Distance is held
    between observations and stays N/A for a player the report could not measure.

    pitch draws the calibrated pitch markings onto every frame where the camera position is known, so a wrong calibration or a
    drifting camera registration is visible as lines that leave the painted markings.
    """
    from .calibration import markings_in_image
    try:
        import imageio_ffmpeg
    except ImportError as e:
        raise RuntimeError("Annotated video needs imageio-ffmpeg (pip install imageio-ffmpeg)") from e
    layers = set(layers)
    out = Path(out)
    teams = json.loads((out / "raw" / "teams.json").read_text())
    calibrated = {int(k) for k, v in report["calibration"]["segments"].items() if v["status"] == "calibrated"}
    status = {}
    if "projection" in layers:
        with (out / "tracks.csv").open(newline="", encoding="utf-8") as tf:
            status = {(int(r["frame"]), r["track_id"]): r["projection_status"] for r in csv.DictReader(tf)}
    w, h = raw.width, raw.height
    motion = _motion_table(out) if "motion" in layers else {}
    last_distance = {}
    target_dir = target_dir or out
    partial = target_dir / "annotated.partial.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{timeline.fps:.6f}",
           "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(partial)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    advisory = {}
    for tid, t in ((jersey or {}).get("tracks") or {}).items():
        r = t["arms"].get("5") or {}
        advisory[int(tid)] = f"~{r['number']}" if r.get("status") == "number" else ("?" if r.get("status") else "")
    try:
        with (out / "raw" / "frames.jsonl").open(encoding="utf-8") as f:
            for line in f:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Video ended before every tracked frame could be rendered")
                r = json.loads(line)
                if control:
                    control.check()
                    control.report("annotate", r["frame"], timeline.n)
                for t in r["tracks"]:
                    tid = t["track_id"]
                    info = teams.get(str(tid), {})
                    colour = REFEREE_COLOUR if info.get("cls") == "referee" else TEAM_COLOURS[info.get("team", 0)]
                    if "teams" not in layers:
                        colour = (230, 230, 230)
                    x1, y1, x2, y2 = (int(v) for v in t["xyxy"])
                    if "boxes" in layers:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                    label = " ".join(p for p in (str(tid) if "ids" in layers else "", advisory.get(tid, "") if "jersey" in layers else "") if p)
                    if label:
                        cv2.putText(frame, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
                    if "projection" in layers:
                        trusted = status.get((r["frame"], str(tid))) == "trusted"
                        cv2.circle(frame, ((x1 + x2) // 2, y2), 5, (80, 200, 80) if trusted else (60, 60, 230), -1)
                    if "motion" in layers and info.get("cls") in ("player", "goalkeeper"):
                        speed, dist = motion.get((tid, r["frame"]), (None, None))
                        if dist is not None:
                            last_distance[tid] = dist
                        held = last_distance.get(tid)
                        x, y = (x1 + x2) // 2 - 34, min(h - 6, y2 + 16)
                        _outlined(frame, "N/A" if speed is None else f"{speed:.1f} km/h", (x, y))
                        _outlined(frame, "N/A" if held is None else f"{held:.1f} m", (x, min(h - 6, y + 16)))
                c = r["camera"]
                if "pitch" in layers and calibrations and c["segment"] in calibrations:
                    to_frame = raw.camera.from_reference(r["frame"])
                    if to_frame is not None:
                        for line in markings_in_image(calibrations[c["segment"]], to_frame, (w, h)):
                            cv2.polylines(frame, [np.int32(np.round(line)).reshape(-1, 1, 2)], False, (255, 0, 255), 1, cv2.LINE_AA)
                if "camera" in layers:
                    known = c["state"] in ("ok", "reference")
                    banner = (f"frame {r['frame']}  t={r['t']:.2f}s  shot {c['segment'] + 1}: {'calibrated' if c['segment'] in calibrated else 'not calibrated'}"
                              f"{'' if known else '  camera position unknown'}")
                    cv2.putText(frame, banner, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, banner, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                if "jersey" in layers and advisory:
                    cv2.putText(frame, "jersey numbers: advisory (~ = predicted, ? = abstain or unreadable)", (10, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                proc.stdin.write(frame.tobytes())
        cap.release()
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the annotated video")
        os.replace(partial, target_dir / "annotated.mp4")
    except BaseException:
        cap.release()
        proc.kill()
        proc.wait()
        proc.stdin.close()
        partial.unlink(missing_ok=True)
        raise
