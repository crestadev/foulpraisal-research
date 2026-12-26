"""Read-only tracking diagnostics for two Lab jobs with identical source footage and saved detections."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

if __package__:
    from .switch_review import SwitchReview, summarize_flags
else:
    from switch_review import SwitchReview, summarize_flags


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
        self.events = []
        self.counts = Counter(links=0, changes=0, shared_endpoint=0, other_changed=0,
                              other_stable=0, other_unmatched=0)

    def observe(self, frame, links, own, other, shared, indices):
        current = {j: (frame, tid, other.get(j), j in shared, [indices[j]]) for j, tid in own.items()}
        for i, j in links.items():
            if i not in self.last:
                continue
            start, tid, counterpart, ambiguous, path = self.last[i]
            path = path + [indices[j]]
            if j not in own:
                if frame-start <= 2:
                    current[j] = (start, tid, counterpart, ambiguous, path)
                continue
            self.counts["links"] += 1
            if tid == own[j]:
                continue
            self.counts["changes"] += 1
            self.events.append(dict(start=start, end=frame, from_id=tid, to_id=own[j],
                                    detection_indices=path, verdict="possible_switch",
                                    reason="source_not_checked" if frame > start+1 else "direct_change"))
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
        indices = [i for i, d in enumerate(a["detections"]) if d["cls"] != "ball" and d["conf"] >= .40]
        dets = [a["detections"][i] for i in indices]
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
            audit.observe(frame, detector_links, matched[side], matched[1-side], disputed[side], indices)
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
                switch_review=dict(before=summarize_flags(audits[0].events), after=summarize_flags(audits[1].events),
                                   scope="Per-run flags. Likely detector crossovers remain in the raw counts. "
                                         "Kit exchanges are separate alerts. Neither check establishes identity."),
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
        colours = {}
        for t in row["tracks"]:
            tid = t["track_id"]
            if tid not in self.players:
                continue
            # Measure the underlying detection, independent of Kalman box smoothing.
            index = t.get("detection_index")
            if (index is not None or t.get("association") == "contact") and t.get("frame_class") == "player":
                # Contact tracks store the detector's native crop result directly in frame coordinates.
                box = row["detections"][index]["xyxy"] if index is not None else t["xyxy"]
                detected = _lime_white(frame, [round(x) for x in box])
                if detected:
                    self.detection_kits[tid][detected] += 1
            kit = _lime_white(frame, t["xyxy"])
            if kit is None:
                continue
            colours[tid] = kit
            hits = self.hits[tid, kit]
            hits.append(row["frame"])
            if len(hits) == self.minimum and hits[-1] - hits[0] < self.window:
                self.sustained[tid].add(kit)
        return colours

    def result(self):
        established = [c for c in self.detection_kits.values()
                       if sum(c.values()) >= self.window and max(c.values()) >= .8*sum(c.values())]
        return dict(outfield_tracks=len(self.players), window_frames=self.window, required_frames=self.minimum,
                    dominant_kit_tracks=len(established), kit_observations=sum(sum(c.values()) for c in established),
                    minority_kit_observations=sum(min(c["lime"], c["white"]) for c in established),
                    both_kits=sum(len(kits) == 2 for kits in self.sustained.values()))


def _check_kits(roots, source, manifest, review):
    import cv2

    with source.open("rb") as video:
        if hashlib.file_digest(video, "sha256").hexdigest() != manifest["input"]["sha256"]:
            raise ValueError("The supplied source does not match the recording.")
    checks = []
    reviewers = [SwitchReview(review[side]["events"], _lime_white) for side in ("before", "after")]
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
                for check, reviewer, line in zip(checks, reviewers, pair):
                    row = json.loads(line)
                    if row["frame"] != index:
                        raise ValueError("Frame records must be sequential for the kit check.")
                    colours = check.observe(frame, row)
                    reviewer.observe(frame, row, colours)
            if cap.read()[0]:
                raise ValueError("Source continues after the saved observations.")
    finally:
        cap.release()
    for side, reviewer in zip(("before", "after"), reviewers):
        review[side] = reviewer.result()
    return dict(before=checks[0].result(), after=checks[1].result(),
                scope="Exploratory lime/white colour check. Cannot detect same-kit swaps or establish identity.")


def contact_window(rows, start, end, *ids):
    """Inspect a fixed interval even if adding a nearby player breaks the isolated-link test."""
    wanted = set(ids)
    if len(wanted) < 2 or len(wanted) != len(ids) or not 0 <= start <= end:
        raise ValueError("Choose an inclusive frame interval and at least two distinct track IDs.")
    counts = Counter(observations=0, all_present=0, all_separate=0, contact_observations=0)
    missing = {}
    next_frame = start
    for row in rows:
        frame = row["frame"]
        if frame < start:
            continue
        if frame != next_frame:
            raise ValueError("The contact window must have consecutive frame records.")
        people = [t for t in row["tracks"] if t["track_id"] in wanted]
        observed = {t["track_id"] for t in people}
        if len(people) != len(observed):
            raise ValueError("Duplicate ID in the contact window.")
        counts["observations"] += len(observed)
        counts["contact_observations"] += sum(t.get("association") == "contact" for t in people)
        if observed == wanted:
            counts["all_present"] += 1
            shared = any(wanted.intersection(s["candidates"]) for s in row.get("shared_boxes", ()))
            counts["all_separate"] += not shared and len({tuple(t["xyxy"]) for t in people}) == len(ids)
        else:
            missing[frame] = sorted(wanted - observed)
        if frame == end:
            return dict(counts, missing=missing)
        next_frame += 1
    raise ValueError("Contact interval extends past the recording.")


def compare(before, after, lime_white_source=None, contact=None):
    roots = (before, after)
    manifests = [json.loads((root / "manifest.json").read_text(encoding="utf-8")) for root in roots]
    inputs = [m["input"] for m in manifests]
    if not inputs[0].get("sha256") or inputs[0] != inputs[1]:
        raise ValueError("Select two outputs from the same recording.")
    with (before / "raw/frames.jsonl").open(encoding="utf-8") as a, (after / "raw/frames.jsonl").open(encoding="utf-8") as b:
        report = compare_frames(map(json.loads, a), map(json.loads, b))
    if lime_white_source is not None:
        report["kit_check"] = _check_kits(roots, lime_white_source, manifests[0], report["switch_review"])
    if contact is not None:
        if len(contact) < 4:
            raise ValueError("Specify start, end and at least two track IDs.")
        window = dict(start=contact[0], end=contact[1], ids=contact[2:],
                      scope="Counts observed boxes. Check identity and ID correspondence in the video.")
        for side, root in zip(("before", "after"), roots):
            with (root / "raw/frames.jsonl").open(encoding="utf-8") as f:
                window[side] = contact_window(map(json.loads, f), *contact)
        report["contact"] = window
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Earlier job's out directory")
    parser.add_argument("after", type=Path, help="New job's out directory")
    parser.add_argument("--lime-white-source", type=Path, help="Original video for an optional lime versus white kit check")
    parser.add_argument("--contact", nargs="+", type=int, help="Inclusive start and end frames followed by the track IDs")
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after, args.lime_white_source, args.contact), indent=2))
