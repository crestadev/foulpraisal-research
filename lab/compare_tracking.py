"""Read-only tracking diagnostics for two Lab jobs with identical source footage and saved detections."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np


def unique_pairs(left, right):
    """Conservative spatial links. Reject ambiguous overlaps in either direction."""
    if not left or not right:
        return {}
    a, b = (np.asarray([row["xyxy"] for row in rows], float) for rows in (left, right))
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2]))
    intersection = wh.prod(2)
    union = (a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1) - intersection
    iou = intersection / np.maximum(1, union)
    possible = iou > .30
    return dict(zip(*np.nonzero((iou >= .50) & (possible.sum(1)[:, None] == 1) & (possible.sum(0) == 1))))


class _ChangeAudit:
    """Keep each run's original endpoints even when the other run withholds a box."""

    def __init__(self):
        self.last = {}
        self.counts = Counter(links=0, changes=0, shared_endpoint=0, other_changed=0,
                              other_stable=0, other_unmatched=0)

    def observe(self, frame, links, own, other, shared):
        current = {j: (frame, tid, other.get(j), j in shared) for j, tid in own.items()}
        for i, j in links.items():
            if i not in self.last:
                continue
            start, tid, counterpart, ambiguous = self.last[i]
            if j not in own:
                if frame-start <= 2:
                    current[j] = self.last[i]
                continue
            self.counts["links"] += 1
            if tid == own[j]:
                continue
            self.counts["changes"] += 1
            self.counts["shared_endpoint"] += ambiguous or j in shared
            if counterpart is None or j not in other:
                self.counts["other_unmatched"] += 1
            else:
                self.counts["other_changed" if counterpart != other[j] else "other_stable"] += 1
        self.last = current


def compare_frames(before, after):
    stats = [Counter(tracks=0, observations=0, gaps=0, single_frame_gaps=0, jumps_50px=0,
                     adjacent_pairs=0, id_changes=0, recovered=0, reconnected=0, shared_boxes=0,
                     withheld_shared_boxes=0, changes_including_short_gaps=0) for _ in range(2)]
    histories = [{}, {}]
    audits = [_ChangeAudit(), _ChangeAudit()]
    previous = None
    links = 0
    extended_links = 0
    carried = {}
    for a, b in zip(before, after, strict=True):
        if any(a[key] != b[key] for key in ("frame", "t", "width", "height", "detections")):
            raise ValueError("Frame alignment or detector outputs differ.")
        frame = a["frame"]
        shots = (a["camera"]["segment"], b["camera"]["segment"])
        dets = [d for d in a["detections"] if d["cls"] != "ball" and d["conf"] >= .40]
        matched, disputed = [], []
        for row, history, counts in zip((a, b), histories, stats):
            tracks = row["tracks"]
            shared = row.get("shared_boxes", ())
            counts["shared_boxes"] += len(shared)
            counts["withheld_shared_boxes"] += sum(bool(d["withheld"]) for d in shared)
            pairs = unique_pairs(dets, tracks)
            marked = {d["detection_index"] for d in shared}
            matched.append({i: tracks[j]["track_id"] for i, j in pairs.items()})
            disputed.append({i for i, j in pairs.items() if tracks[j].get("detection_index") in marked})
            for track in tracks:
                tid = track["track_id"]
                x, y, right, bottom = track["xyxy"]
                centre = ((x + right) / 2, (y + bottom) / 2)
                counts["observations"] += 1
                counts["recovered"] += track.get("association") == "recovered"
                counts["reconnected"] += track.get("association") == "reconnected"
                if tid in history:
                    last, pos = history[tid]
                    if frame == last + 1:
                        counts["adjacent_pairs"] += 1
                        counts["jumps_50px"] += math.dist(pos, centre) >= 50
                    else:
                        counts["gaps"] += 1
                        counts["single_frame_gaps"] += frame == last + 2
                history[tid] = frame, centre
        # Keep the same two endpoints in both runs even if either tracker abstains
        # between them. Every intervening detector link must still be unique.
        current = {j: (frame, (matched[0][j], matched[1][j])) for j in matched[0].keys() & matched[1].keys()}
        continuous = previous and previous[0] == shots and frame == previous[2]+1
        detector_links = unique_pairs(previous[1], dets) if continuous else {}
        for side, audit in enumerate(audits):
            audit.observe(frame, detector_links, matched[side], matched[1-side], disputed[side])
        for i, j in detector_links.items():
            if i not in carried:
                continue
            last, old = carried[i]
            if j in current:
                extended_links += 1
                links += frame == last+1
                for tid, next_id, counts in zip(old, current[j][1], stats):
                    counts["changes_including_short_gaps"] += tid != next_id
                    counts["id_changes"] += frame == last+1 and tid != next_id
            elif frame-last <= 2:
                current[j] = (last, old)
        previous, carried = (shots, dets, frame), current
    for counts, history in zip(stats, histories):
        counts["tracks"] = len(history)
    return dict(before=stats[0], after=stats[1], shared_links=links, links_including_short_gaps=extended_links,
                change_audit=dict(before=audits[0].counts, after=audits[1].counts),
                scope="All tracked people including officials. ID changes on shared isolated links are a proxy only.")


def _lime_white(frame, box):
    """Exploratory check for bright lime versus white kits. Never used by the tracker."""
    x, y, right, bottom = map(int, box)
    w, h = right - x, bottom - y
    if x <= 2 or right >= frame.shape[1] - 2 or w < 7:
        return None
    crop = frame[max(0, y+h//6):max(0, y+h//2), x+w//4:x+w*3//4]
    if not crop.size:
        return None
    bgr = crop.reshape(-1, 3).astype(float)
    bright = bgr[bgr[:, 1] >= max(155, np.percentile(bgr[:, 1], 65))]
    if len(bright) < 8:
        return None
    difference = np.median(bright[:, 1] - bright[:, 0])
    return "lime" if difference > 65 else "white" if difference < 18 else None


class KitCheck:
    """Flag a track only after strong evidence of both kits in separate windows."""

    def __init__(self, players, fps):
        self.players = players
        self.window = max(1, round(fps))
        self.minimum = math.ceil(.8 * self.window)
        self.hits = defaultdict(lambda: deque(maxlen=self.minimum))
        self.sustained = defaultdict(set)
        self.detection_kits = defaultdict(Counter)

    def observe(self, frame, row):
        for t in row["tracks"]:
            tid = t["track_id"]
            if tid not in self.players:
                continue
            # Measure the underlying detection, independent of Kalman box smoothing.
            index = t.get("detection_index")
            if index is not None and t.get("frame_class") == "player":
                box = row["detections"][index]["xyxy"]
                detected = _lime_white(frame, [round(x) for x in box])
                if detected:
                    self.detection_kits[tid][detected] += 1
            kit = _lime_white(frame, t["xyxy"])
            if kit is None:
                continue
            hits = self.hits[tid, kit]
            hits.append(row["frame"])
            if len(hits) == self.minimum and hits[-1] - hits[0] < self.window:
                self.sustained[tid].add(kit)

    def result(self):
        established = [c for c in self.detection_kits.values()
                       if sum(c.values()) >= self.window and max(c.values()) >= .8*sum(c.values())]
        return dict(outfield_tracks=len(self.players), window_frames=self.window, required_frames=self.minimum,
                    dominant_kit_tracks=len(established), kit_observations=sum(sum(c.values()) for c in established),
                    minority_kit_observations=sum(min(c["lime"], c["white"]) for c in established),
                    both_kits=sum(len(kits) == 2 for kits in self.sustained.values()))


def _check_kits(roots, source, manifest):
    import cv2

    with source.open("rb") as video:
        if hashlib.file_digest(video, "sha256").hexdigest() != manifest["input"]["sha256"]:
            raise ValueError("The supplied source does not match the recording.")
    checks = []
    for root in roots:
        teams = json.loads((root / "raw/teams.json").read_text(encoding="utf-8"))
        players = {int(k) for k, team in teams.items() if team["cls"] == "player"}
        checks.append(KitCheck(players, manifest["timeline"]["fps"]))
    cap = cv2.VideoCapture(str(source))
    try:
        with (roots[0] / "raw/frames.jsonl").open(encoding="utf-8") as a, (roots[1] / "raw/frames.jsonl").open(encoding="utf-8") as b:
            for index, pair in enumerate(zip(a, b, strict=True)):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Source ended before the saved observations.")
                for check, line in zip(checks, pair):
                    row = json.loads(line)
                    if row["frame"] != index:
                        raise ValueError("Frame records must be sequential for the kit check.")
                    check.observe(frame, row)
            if cap.read()[0]:
                raise ValueError("Source continues after the saved observations.")
    finally:
        cap.release()
    return dict(before=checks[0].result(), after=checks[1].result(),
                scope="Exploratory lime/white colour check. Cannot detect same-kit swaps or establish identity.")


def compare(before, after, lime_white_source=None):
    roots = (before, after)
    manifests = [json.loads((root / "manifest.json").read_text(encoding="utf-8")) for root in roots]
    inputs = [m["input"] for m in manifests]
    if not inputs[0].get("sha256") or inputs[0] != inputs[1]:
        raise ValueError("Select two outputs from the same recording.")
    with (before / "raw/frames.jsonl").open(encoding="utf-8") as a, (after / "raw/frames.jsonl").open(encoding="utf-8") as b:
        report = compare_frames(map(json.loads, a), map(json.loads, b))
    if lime_white_source is not None:
        report["kit_check"] = _check_kits(roots, lime_white_source, manifests[0])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Earlier job's out directory")
    parser.add_argument("after", type=Path, help="New job's out directory")
    parser.add_argument("--lime-white-source", type=Path, help="Original video for an optional lime versus white kit check")
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after, args.lime_white_source), indent=2))
