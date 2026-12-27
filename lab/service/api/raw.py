"""Raw inference inspection: paginated frame records joined with team, jersey and projection data. Read-only over a job's output."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

from .store import read_json

_cache = {}


def _keyed(path, build):
    path = Path(path)
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _cache:
        for old in [k for k in _cache if k[0] == key[0]]:
            del _cache[old]
        _cache[key] = build(path)
    return _cache[key]


def _offsets(path):
    offsets, pos = [], 0
    with path.open("rb") as f:
        for line in f:
            offsets.append(pos)
            pos += len(line)
    return offsets


def _projection_by_frame(path):
    grouped = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            grouped[int(r["frame"])][r["track_id"]] = dict(
                x_m=float(r["pitch_x_m"]) if r["pitch_x_m"] else None, y_m=float(r["pitch_y_m"]) if r["pitch_y_m"] else None, status=r["projection_status"],
                appearance_cosine=float(r["appearance_cosine"]) if r["appearance_cosine"] else None, iou=float(r["iou_with_detection"]) if r["iou_with_detection"] else None)
    return grouped


def _movement_count(path):
    with path.open(encoding="utf-8") as f:
        return max(sum(1 for _ in f) - 1, 0)


def provenance(out):
    manifest = read_json(Path(out) / "manifest.json") or {}
    stages = manifest.get("stages", {})
    det = stages.get("detector", {})
    return dict(
        detector=det, appearance=stages.get("appearance"), tracker=stages.get("tracker"), camera=stages.get("camera"), jersey=stages.get("jersey"),
        calibration=(read_json(Path(out) / "report.json") or {}).get("calibration", {}).get("mode") or stages.get("calibration"), input=manifest.get("input"),
        label=("SCRIPTED SYNTHETIC DETECTIONS (not a model): " + det.get("name", "")) if det.get("kind") == "scripted_synthetic"
        else f"Model inference: {det.get('name', 'unknown detector')}", files=dict(frames="raw/frames.jsonl", tracks="tracks.csv", movement="movement_observations.csv"))


def frames(out, offset, limit):
    out = Path(out)
    path = out / "raw" / "frames.jsonl"
    offsets = _keyed(path, _offsets)
    teams = read_json(out / "raw" / "teams.json") or {}
    jersey = (read_json(out / "raw" / "jersey.json") or {}).get("tracks", {})
    proj = _keyed(out / "tracks.csv", _projection_by_frame)
    items = []
    with path.open("rb") as f:
        for i in range(offset, min(offset + limit, len(offsets))):
            f.seek(offsets[i])
            r = json.loads(f.readline())
            for t in r["tracks"]:
                tid = str(t["track_id"])
                t["team"] = teams.get(tid, {}).get("team")
                t["track_class"] = teams.get(tid, {}).get("cls")
                t["role_reason"] = teams.get(tid, {}).get("role_reason")
                t["primary_votes"] = teams.get(tid, {}).get("primary_votes")
                t["supporting_official_tracks"] = teams.get(tid, {}).get("supporting_official_tracks", [])
                t["team_status"] = teams.get(tid, {}).get("status")
                t["projection"] = proj.get(r["frame"], {}).get(tid)
                arms = (jersey.get(tid) or {}).get("arms", {})
                visual = (jersey.get(tid) or {}).get("visible_digits")
                if visual:
                    t["visible_digits"] = {k: visual.get(k) for k in ("status", "number", "votes", "support", "reason")}
                t["jersey"] = {a: {k: v.get(k) for k in ("status", "number", "candidate_number", "confidence", "top_k", "frames_used", "mode")} for a, v in arms.items()}
            items.append(r)
    return dict(total=len(offsets), offset=offset, limit=limit, items=items, provenance=provenance(out))


def movement(out, offset, limit, track_id=None):
    path = Path(out) / "movement_observations.csv"
    total = _keyed(path, _movement_count)
    with path.open(newline="", encoding="utf-8") as f:
        rows = (r for r in csv.DictReader(f) if track_id is None or r["track_id"] == str(track_id))
        if track_id is not None:
            matched = list(rows)
            total, items = len(matched), matched[offset:offset + limit]
        else:
            items = list(islice(rows, offset, offset + limit))
    return dict(total=total, offset=offset, limit=limit, provenance=provenance(out), items=[
        dict(track_id=int(r["track_id"]), frame=int(r["frame"]), t=float(r["t"]), pitch_x_m=float(r["pitch_x_m"]), pitch_y_m=float(r["pitch_y_m"]),
             speed_kmh=float(r["speed_kmh"]) if r["speed_kmh"] else None,
             cumulative_distance_m=float(r["cumulative_distance_m"]) if r.get("cumulative_distance_m") else None) for r in items])


def review_frames(out, start, stop):
    """Read a bounded window of player boxes and the exact values used in movement exports."""
    by_frame = [[] for _ in range(stop - start)]
    legacy = {}
    with (out / "tracks.csv").open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if "movement_reason" not in rows.fieldnames:
            # Older jobs have separate measurements. Never rewrite them just to display them.
            with (out / "movement_observations.csv").open(newline="", encoding="utf-8") as old:
                for row in csv.DictReader(old):
                    if start <= int(row["frame"]) < stop:
                        legacy[row["frame"], row["track_id"]] = row
        for r in rows:
            index = int(r["frame"])
            if index >= stop:
                break
            if index < start or r["class"] not in ("player", "goalkeeper"):
                continue
            m = legacy.get((r["frame"], r["track_id"]), r)
            reason = r.get("movement_reason") or (r["projection_status"] if r["projection_status"] != "trusted" else None)
            by_frame[index - start].append(dict(
                id=r["track_id"], team=int(r["team"] or 0), box=[float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                x=float(r["pitch_x_m"]) if r["pitch_x_m"] else None, y=float(r["pitch_y_m"]) if r["pitch_y_m"] else None,
                speed=float(m["speed_kmh"]) if m.get("speed_kmh") else None,
                distance=float(m["cumulative_distance_m"]) if m.get("cumulative_distance_m") else None,
                reason=reason, run=r.get("run_id") or None, shot=r.get("shot")))
    return by_frame
