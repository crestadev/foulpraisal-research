"""Describe two different jersey-off Lab recordings without matching people across them."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

if __package__:
    from .compare_tracking import unique_pairs
else:
    from compare_tracking import unique_pairs


def _ratio(value, total):
    return value / total if total else None


def continuity(rows, player_ids, frame_count):
    """Count returns after gaps and ID changes on isolated links within each shot."""
    last_seen = {}
    previous_shot, previous_dets, previous_ids = None, [], {}
    links = changes = role_changes = gaps = observations = frames = 0
    heights = []
    for row in rows:
        frame, shot, tracks = row["frame"], row["camera"]["segment"], row["tracks"]
        if frame != frames:
            raise ValueError("Expected consecutive frames starting at zero")
        frames += 1
        if shot != previous_shot or shot is None:
            last_seen.clear()
            previous_dets = []
        for track in tracks:
            tid = track["track_id"]
            if tid in last_seen:
                gaps += frame > last_seen[tid] + 1
            last_seen[tid] = frame
            observations += 1
            if str(tid) in player_ids:
                heights.append(track["xyxy"][3] - track["xyxy"][1])

        # Same isolated-link definition as compare_tracking, applied to one clip at a time.
        dets = [d for d in row["detections"] if d["cls"] != "ball" and d["conf"] >= .40]
        ids = {i: tracks[j]["track_id"] for i, j in unique_pairs(dets, tracks).items()}
        for i, j in unique_pairs(previous_dets, dets).items():
            if i in previous_ids and j in ids:
                links += 1
                if previous_ids[i] != ids[j]:
                    changes += 1
                    role_changes += (str(previous_ids[i]) in player_ids) != (str(ids[j]) in player_ids)
        previous_shot, previous_dets, previous_ids = shot, dets, ids

    if frames != frame_count:
        raise ValueError("The saved frame count does not match the report")
    return dict(person_observations=observations, gaps=gaps,
                gaps_per_1000_observations=_ratio(gaps * 1000, observations),
                adjacent_isolated_links=links, id_change_flags=changes,
                flags_crossing_player_official_roles=role_changes,
                flags_per_1000_links=_ratio(changes * 1000, links),
                player_box_height_median_px=median(heights) if heights else None)


def movement(report):
    players = report["player_table"]
    measured = [p for p in players if p["status"] == "measured"]
    seconds = sum(p["observed_seconds"] for p in measured)
    metres = sum(p["observed_distance_m"] for p in measured)
    coverage = report["motion_coverage"]
    n = coverage["observations"]
    return dict(player_tracks=len(players), measured_tracks=len(measured),
                coverage_counts=coverage, speed_fraction=_ratio(coverage["speeds"], n),
                distance_fraction=_ratio(coverage["distances"], n),
                measured_player_seconds=seconds, observed_metres=metres if seconds else None,
                pooled_kmh=_ratio(3.6 * metres, seconds), metres_per_player_minute=_ratio(60 * metres, seconds),
                peak_kmh=max((p["max_speed_kmh"] for p in measured if p["max_speed_kmh"] is not None), default=None),
                sprints=sum(p["sprints"] for p in measured) if seconds else None)


def _camera(report):
    shots = {}
    for key, segment in report["calibration"]["segments"].items():
        status = shots[key] = dict(status=segment["status"])
        if "assessment" in segment:
            a = segment["assessment"]
            status.update(inliers=a["inliers"], points=a["points"], grade=a["consistency_grade"],
                          pitch_fraction=a["pitch_coverage_fraction"], warnings=a["warnings"],
                          median_m_per_px=(a.get("sensitivity") or {}).get("median_m_per_px"),
                          loo_median_m=(a.get("leave_one_out_m") or {}).get("median"))
    return dict(usable_fraction=report["camera"]["usable_fraction"], shots=shots,
                boot_observations=(report.get("geometry") or {}).get("boot_observations"),
                pan=report.get("pan"))


def _settings(manifest, report):
    stages, cfg = manifest["stages"], manifest["config"]
    if stages["jersey"] is not None or cfg["visible_digits"] or report["jersey"]["status"] != "not_run":
        raise ValueError("Both recordings must have jersey recognition off")
    assoc = stages["association"]
    settings = {k: stages[k] for k in ("tracker", "movement", "camera", "calibration")}
    settings.update({k: stages.get(k) for k in ("geometry", "pan", "touchline")})
    for name in ("detector", "appearance"):
        digest = stages[name].get("weights_sha256")
        if not digest:
            raise ValueError(f"Missing {name} weight fingerprint")
        settings[name] = digest
    # Frame budgets scale with FPS. Compare their policy and the configured thresholds.
    settings["association"] = {k: assoc[k] for k in ("policy", "w_iou", "w_app", "cosine_distance_limit")}
    settings["contact_resolution"] = {k: assoc["contact_resolution"][k] for k in
                                      ("scale", "retry_scale", "confidence", "appearance_limit")}
    settings["config"] = cfg
    settings["pitch"] = report["pitch"]
    return settings


def _read(root):
    sums = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
    for name in ("manifest.json", "report.json", "raw/frames.jsonl"):
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sums.get(name):
                raise ValueError(f"Missing or mismatched checksum for {name}")
    manifest, report = (json.loads((root / name).read_text(encoding="utf-8"))
                        for name in ("manifest.json", "report.json"))
    if not manifest["input"].get("sha256") or manifest["input"]["frames"] != report["frame_count"]:
        raise ValueError("Missing source fingerprint or inconsistent frame count")
    return manifest, report


def _summary(root, manifest, report):
    source, timeline = manifest["input"], manifest["timeline"]
    with (root / "raw" / "frames.jsonl").open(encoding="utf-8") as stream:
        stats = continuity(map(json.loads, stream), report["players"], report["frame_count"])
    return dict(frames=source["frames"], fps=timeline["fps"], irregular=timeline["irregular"],
                size=[source["width"], source["height"]], tracking=stats,
                camera=_camera(report), movement=movement(report))


def compare(first, second):
    a, b = _read(first), _read(second)
    if a[0]["input"]["sha256"] == b[0]["input"]["sha256"]:
        raise ValueError("Use compare_tracking.py for the same recording")
    if _settings(*a) != _settings(*b):
        raise ValueError("Model, association, pitch or processing settings differ")
    return dict(first=_summary(first, *a), second=_summary(second, *b),
                scope="Descriptive only. Confirm distinct matches separately. Tracking includes officials. "
                      "ID flags are proxies. Roles use the saved classification. "
                      "Movement uses measured player and goalkeeper tracks. "
                      "Landmark consistency does not establish physical accuracy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="First job's out directory")
    parser.add_argument("second", type=Path, help="Second job's out directory")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.first, args.second), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
