"""JSON and CSV export of the pipeline's raw and derived records, and browser-compatible annotated video (H.264, yuv420p, faststart)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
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
                     "pitch_x_m", "pitch_y_m", "projection_status", "speed_kmh", "cumulative_distance_m", "movement_reason", "run_id", "shot",
                     "foot_x_px", "foot_y_px", "foot_source"])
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
                    foot_x = foot_y = foot_source = ""
                    speed = distance = reason = run_id = ""
                    status = "not_a_tracked_person"
                    if s is not None:
                        p = pointer[tid]
                        pointer[tid] += 1
                        speed = round(float(s["speed_kmh"][p]), 2) if np.isfinite(s["speed_kmh"][p]) else ""
                        distance = round(float(s["cumulative_distance_m"][p]), 2) if np.isfinite(s["cumulative_distance_m"][p]) else ""
                        reason = s["reason"][p] or s["movement_reason"][p] or ""
                        run_id = s["run_id"][p] or ""
                        if np.isfinite(s["xy"][p]).all():
                            x, y, status = round(float(s["xy"][p][0]), 3), round(float(s["xy"][p][1]), 3), "trusted"
                            foot_x, foot_y = (round(float(v), 3) for v in s["foot_px"][p])
                            foot_source = "boot_blend" if s["boot_used"][p] else "box"
                        else:
                            status = s["reason"][p] or "untrusted"
                    wt.writerow([r["frame"], r["t"], tid, teams.get(str(tid), {}).get("cls", t["frame_class"]), teams.get(str(tid), {}).get("team", 0),
                                 "" if t["conf"] is None else t["conf"], "" if t["iou"] is None else t["iou"], *t["xyxy"],
                                 "" if t["appearance_cosine"] is None else t["appearance_cosine"], "" if x is None else x, "" if y is None else y,
                                 status, speed, distance, reason, run_id, c["segment"], foot_x, foot_y, foot_source])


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
            "max_speed_kmh", "sprints", "runs", "discontinuities", "rejected_steps", "distance_scope", "visible_seconds", "first_frame"]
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
    fields = ["track_id", "class", "frame_budget", "status", "number", "candidate_number", "confidence", "frames_used", "mode", "top_k"]
    if (jersey or {}).get("visible_digits"):
        fields += ["support", "votes", "reason", "evidence_frames"]
    for tid, t in ((jersey or {}).get("tracks") or {}).items():
        for arm, r in t["arms"].items():
            top = r.get("top_k") or []
            rows.append([tid, t["class_"], arm, r.get("status"), r.get("number"), r.get("candidate_number"), r.get("confidence"), r.get("frames_used"),
                         r.get("mode"), ";".join(f"{e['number']}:{e['probability']:.4f}" for e in top)])
            rows[-1].extend([""] * (len(fields) - len(rows[-1])))
        if t.get("visible_digits"):
            v = t["visible_digits"]
            rows.append([tid, t["class_"], v["frame_budget"], v["status"], v["number"], None, None, v["frames_used"],
                         v["mode"], "", v["support"], v["votes"], v["reason"], ";".join(map(str, v["evidence_frames"]))])
    _csv(out / "jersey_advisory.csv", fields, rows)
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
                table[(int(r["track_id"]), int(r["frame"]))] = tuple(
                    _measurement(r.get(k)) for k in ("speed_kmh", "cumulative_distance_m"))
    return table


def _measurement(value):
    if value is None or not value.strip():
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _shirt_suggestions(report):
    """Only the active reader's accepted advisory can put a shirt number on the video."""
    suggestions = {}
    for tid, player in report["players"].items():
        result = player.get("jersey_advisory") or {}
        number = result.get("number")
        if result.get("status") == "number" and type(number) is int and 1 <= number <= 99:
            suggestions[int(tid)] = f"~{number}"
    return suggestions


def _intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _label_rect(box, size, bounds, occupied, players, preferred=None):
    """Find the closest clear slot to the previous anchor, or to the player for new tracks."""
    left, top, right, bottom = bounds
    w, h = size
    if right - left < w or bottom - top < h:
        return None
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    tx, ty = preferred if preferred is not None else (cx, cy)
    x = min(max(left, tx - w // 2), right - w)
    y = min(max(top, ty - h // 2), bottom - h)
    first = (x, y, x + w, y + h)
    if not any(_intersects(first, other) for other in occupied) and not any(_intersects(first, p) for p in players):
        return first
    xs = {left, right - w, x, x1 - w - 4, x2 + 4}
    ys = {top, bottom - h, y, y1 - h - 4, y2 + 4}
    for a, b, c, d in occupied:
        xs.update((a - w - 2, c + 2))
        ys.update((b - h - 2, d + 2))
    # A few pixels of clearance are often enough when the camera pans past a neighbour.
    for a, b, c, d in players:
        if _intersects((x - w, y - h, x + 2*w, y + 2*h), (a, b, c, d)):
            xs.update((a - w - 3, c + 3))
            ys.update((b - h - 3, d + 3))
    xs = [i for i in xs if left <= i <= right - w]
    ys = [j for j in ys if top <= j <= bottom - h]
    candidates = sorted(((i, j, i + w, j + h) for i in xs for j in ys),
                        key=lambda r: ((r[0] - x) ** 2 + (r[1] - y) ** 2, r))
    fallback = None
    for rect in candidates:
        if any(_intersects(rect, other) for other in occupied):
            continue
        if not any(_intersects(rect, player) for player in players):
            return rect
        if fallback is None:
            fallback = rect
    return fallback


def _label_lines(label, movement):
    speed, distance = movement if movement is not None else (None, None)
    if distance is not None:
        label = f"{label}  {distance:.1f} m".strip()
    lines = [label] if label else []
    if speed is not None:
        lines.append(f"{speed:.1f} km/h")
    return lines


class LabelLayout:
    """One renderer's geometry only. Never retain a value, box, or identity for drawing across a gap."""

    def __init__(self):
        self.previous = {}
        self.shot = None

    def arrange(self, items, bounds, players, index, shot):
        if self.shot != shot:
            self.previous.clear()
            self.shot = shot
        self.previous = {k: v for k, v in self.previous.items() if 0 < index - v[0] <= 5}
        occupied, result, pending = [], {}, []
        for tid, box, size in sorted(items):
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            w, h = size
            prior = self.previous.get(tid)
            anchor = None
            if prior:
                _, px, py, (a, b, c, d) = prior
                dx, dy = (a + c) // 2 - px, (b + d) // 2 - py
                # Pull displaced cards back gradually when space reopens.
                # Reserve space for a digit boundary or a temporarily unavailable speed.
                w, h = max(w, c - a), max(h, d - b)
                radius = max(1, math.hypot(dx, dy))
                reach = max(w * .55, (box[3] - box[1] + h) / 2 + 5)
                # Limit inertia in a crowd so a card cannot get stranded far from its player.
                keep = min(radius, reach + h / 2, max(reach, radius - 4)) / radius
                anchor = (cx + round(dx * keep), cy + round(dy * keep))
                x, y = anchor[0] - w // 2, anchor[1] - h // 2
                rect = (x, y, x + w, y + h)
                if (x >= bounds[0] and y >= bounds[1] and x + w <= bounds[2] and y + h <= bounds[3]
                        and not any(_intersects(rect, r) for r in occupied)
                        and not any(_intersects(rect, r) for r in players)):
                    result[tid] = rect
                    occupied.append(rect)
                    self.previous[tid] = (index, cx, cy, rect)
                    continue
            pending.append((tid, box, (w, h), anchor, cx, cy))
        # Preserve slots first so one newly visible player cannot rearrange the entire group.
        for tid, box, size, anchor, cx, cy in sorted(pending, key=lambda t: t[3] is None):
            rect = _label_rect(box, size, bounds, occupied, players, anchor)
            if rect is not None:
                result[tid] = rect
                occupied.append(rect)
                self.previous[tid] = (index, cx, cy, rect)
        return result


def _draw_labels(frame, labels, players, captions, *, layout=None, ids=None, index=0, shot=0):
    h, w = frame.shape[:2]
    scale = min(0.59, max(0.40, w / 2300))
    line_height = int(30 * scale) + 4
    top = 4
    for caption in captions:
        width = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        _outlined(frame, caption, (6, top + line_height - 5), scale * min(1, (w - 12) / max(1, width)))
        top += line_height
    bounds = (3, top + 2, w - 3, int(h * 0.78))
    ids = range(len(labels)) if ids is None else ids
    items, placed = [], []
    for tid, (box, colour, lines) in zip(ids, labels, strict=True):
        width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for line in lines)
        items.append((tid, box, (width + 12, line_height * len(lines) + 3)))
    rects = (layout or LabelLayout()).arrange(items, bounds, players, index, shot)
    for tid, (box, colour, lines) in zip(ids, labels, strict=True):
        rect = rects.get(tid)
        if rect is None:
            continue  # No space even after allowing a label over a box.
        placed.append((rect, colour, lines))
        x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        end = (min(max(x, rect[0]), rect[2]), min(max(y, rect[1]), rect[3]))
        cv2.line(frame, (x, y), end, colour, 1, cv2.LINE_AA)
    # Draw backgrounds last so leaders, markings and boxes never cross the text.
    for (x, y, right, bottom), colour, lines in placed:
        cv2.rectangle(frame, (x, y), (right - 1, bottom - 1), (26, 22, 17), -1)
        cv2.rectangle(frame, (x, y), (x + 2, bottom - 1), colour, -1)
        for index, line in enumerate(lines, 1):
            inset = (bottom - y - 3 - line_height * len(lines)) // 2
            cv2.putText(frame, line, (x + 6, y + inset + index * line_height - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (255, 255, 255), 1, cv2.LINE_AA)
    return [rect for rect, _, _ in placed]


def _gap_boxes(raw, timeline):
    """Display-only positions between two nearby observations. Never feed back into tracking or statistics."""
    camera = raw.camera
    usable = camera.usable
    gaps = {}
    for tid, track in raw.tracks.items():
        frames = np.asarray(track["frames"], int)
        boxes = np.asarray(track["boxes"], float).reshape(-1, 2, 2)
        for j in np.flatnonzero(np.isin(np.diff(frames), (2, 3))):
            a, b = frames[j:j+2]
            dt = timeline.t[b] - timeline.t[a]
            if (not 0 < dt <= .125 or not usable[a:b+1].all()
                    or not np.all(camera.segment[a:b+1] == camera.segment[a])
                    or not all(track["conf"][k] >= .4 for k in (j, j+1))):
                continue
            # Compare and interpolate in the same view, even during camera motion.
            endpoints = np.array([camera.map_to_reference([f, f], boxes[k]) for f, k in ((a, j), (b, j+1))])
            heights = endpoints[:, 1, 1] - endpoints[:, 0, 1]
            if (not np.isfinite(endpoints).all() or min(heights) <= 0 or max(heights) > 1.3 * min(heights)
                    or np.linalg.norm(endpoints[1, 1] - endpoints[0, 1]) > .5 * min(heights)):
                continue
            for i in range(a+1, b):
                fraction = (timeline.t[i] - timeline.t[a]) / dt
                points = endpoints[0] + fraction * (endpoints[1] - endpoints[0])
                box = cv2.perspectiveTransform(points[None], camera.from_reference(i)).reshape(4)
                if 0 <= box[0] < box[2] < raw.width and 0 <= box[1] < box[3] < raw.height:
                    gaps.setdefault(i, []).append(dict(track_id=tid, xyxy=box.tolist(), estimated=True))
    return gaps


def _visible_tracks(observations, candidates):
    from .stages import iou
    visible = list(observations)
    for candidate in candidates:
        if all(iou(candidate["xyxy"], t["xyxy"]) < .5 for t in visible):
            visible.append(candidate)
    return visible


def _display_people(row, estimates):
    """Draw one outline per unresolved group, even during a brief weak recovery."""
    shared = row.get("shared_boxes", ())
    shared_indices = {item["detection_index"] for item in shared}
    visible = [o for o in row["tracks"] if o.get("detection_index") not in shared_indices]
    occupied = {o["track_id"] for o in visible}
    groups = {}
    for item in shared:
        ids = tuple(item["candidates"])
        x, y, r, b = row["detections"][item["detection_index"]]["xyxy"]
        left, top, right, bottom = groups.get(ids, (x, y, r, b))
        groups[ids] = [min(left, x), min(top, y), max(right, r), max(bottom, b)]
    for ids, box in groups.items():
        if occupied.isdisjoint(ids):
            visible.append(dict(candidates=list(ids), xyxy=box))
        occupied.update(ids)
    return _visible_tracks(visible, [e for e in estimates if e["track_id"] not in occupied])


def annotated_video(video, out, raw, timeline, jersey, report, layers=("boxes", "ids", "teams", "jersey", "camera", "pitch", "motion"), control=None, calibrations=None, *, target_dir=None):
    """Layers: boxes, ids, teams, jersey, camera, projection, pitch, motion. Written to a partial file and renamed on success.

    Movement labels use the frame's measured speed and cumulative observed distance.
    Missing fields are omitted and counted in the frame summary. No older observation is carried forward.

    pitch draws the calibrated pitch markings onto every frame where the camera position is known, so a wrong calibration or a
    drifting camera registration is visible as lines that leave the painted markings.
    """
    from .calibration import markings_in_image
    from .pan import for_pitch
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
            status = {(int(r["frame"]), r["track_id"]): (r["projection_status"], r.get("foot_y_px")) for r in csv.DictReader(tf)}
    w, h = raw.width, raw.height
    motion = _motion_table(out) if "motion" in layers else {}
    estimates = _gap_boxes(raw, timeline) if "boxes" in layers else {}
    pitch_camera, _ = for_pitch(raw.camera, getattr(raw, "pan_evidence", None), calibrations or {})
    target_dir = target_dir or out
    partial = target_dir / "annotated.partial.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{timeline.fps:.6f}",
           "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(partial)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    advisory = _shirt_suggestions(report) if "jersey" in layers and jersey else {}
    layout = LabelLayout()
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
                labels, label_ids, players, captions = [], [], [], []
                visible = speeds = distances = 0
                for t in _display_people(r, estimates.get(r["frame"], ())):
                    x1, y1, x2, y2 = (int(v) for v in t["xyxy"])
                    players.append((x1, y1, x2, y2))
                    if "candidates" in t:
                        neutral = (220, 220, 220)
                        if "boxes" in layers:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), neutral, 1)
                        if "ids" in layers:
                            label = " / ".join(f"T{k}" for k in t["candidates"]) + " ?"
                            labels.append((players[-1], neutral, [label]))
                            label_ids.append(-min(t["candidates"]))  # separate layout key for the group
                        continue
                    tid = t["track_id"]
                    estimated = t.get("estimated", False)
                    info = teams.get(str(tid), {})
                    colour = REFEREE_COLOUR if info.get("cls") == "referee" else TEAM_COLOURS[info.get("team", 0)]
                    if "teams" not in layers:
                        colour = (230, 230, 230)
                    if estimated:
                        for x, sx in ((x1, 1), (x2, -1)):
                            for y, sy in ((y1, 1), (y2, -1)):
                                cv2.line(frame, (x, y), (x + sx * min(9, (x2-x1)//3), y), colour, 2)
                                cv2.line(frame, (x, y), (x, y + sy * min(12, (y2-y1)//3)), colour, 2)
                    elif "boxes" in layers:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                    track_label = f"T{tid}" + ("*" if estimated else "") if "ids" in layers else ""
                    label = " ".join(p for p in (track_label, "" if estimated else advisory.get(tid, "")) if p)
                    if "projection" in layers and not estimated:
                        state, foot_y = status.get((r["frame"], str(tid)), (None, None))
                        dot = ((x1 + x2) // 2, round(float(foot_y)) if foot_y else y2)
                        cv2.circle(frame, dot, 5, (80, 200, 80) if state == "trusted" else (60, 60, 230), -1)
                    show_motion = not estimated and "motion" in layers and info.get("cls") in ("player", "goalkeeper")
                    measurement = None
                    if show_motion:
                        measurement = motion.get((tid, r["frame"]), (None, None))
                        visible += 1
                        speeds += measurement[0] is not None
                        distances += measurement[1] is not None
                    lines = _label_lines(label, measurement)
                    if lines:
                        labels.append((players[-1], colour, lines))
                        label_ids.append(tid)
                c = r["camera"]
                if "pitch" in layers and calibrations and c["segment"] in calibrations:
                    to_frame = pitch_camera.from_reference(r["frame"])
                    if to_frame is not None:
                        for line in markings_in_image(calibrations[c["segment"]], to_frame, (w, h)):
                            pixels = pitch_camera.image_pixels(r["frame"], line)
                            cv2.polylines(frame, [np.int32(np.round(pixels)).reshape(-1, 1, 2)], False, (255, 0, 255), 1, cv2.LINE_AA)
                if "camera" in layers:
                    known = c["state"] in ("ok", "reference")
                    banner = (f"frame {r['frame']}  t={r['t']:.2f}s  shot {c['segment'] + 1}: {'calibrated' if c['segment'] in calibrated else 'not calibrated'}"
                              f"{'' if known else '  camera position unknown'}")
                    captions.append(banner)
                legend = ["T = track ID"] if "ids" in layers else []
                if estimates:
                    legend.append("* = estimated box" if "ids" in layers else "Corner marks = estimated box")
                if "jersey" in layers and jersey:
                    label = "~ = visible digits (experimental)" if jersey.get("visible_digits") else "~ = suggested shirt number"
                    legend.append(label if advisory else "No shirt numbers accepted")
                if legend:
                    captions.append("   |   ".join(legend))
                if visible:
                    gaps = "   |   Missing values omitted" if min(speeds, distances) < visible else ""
                    captions.append(f"Speed {speeds}/{visible}   |   Observed distance {distances}/{visible}{gaps}")
                _draw_labels(frame, labels, players, captions, layout=layout, ids=label_ids,
                             index=r["frame"], shot=c["segment"])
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
