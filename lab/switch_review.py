"""Conservative source-video review of short-gap detector links. Never changes tracks."""
from collections import defaultdict, deque
from itertools import pairwise

import numpy as np


def summarize_flags(events, exchanges=None):
    explained = sum(e["verdict"] == "likely_detector_crossover" for e in events)
    return dict(raw_flags=len(events), likely_detector_crossovers=explained,
                needs_review=len(events) > explained or bool(exchanges),
                remaining_flags=len(events)-explained, events=events,
                kit_exchange_alerts=exchanges, source_checked=exchanges is not None)


def _overlap(a, b):
    def area(box):
        return (box[2]-box[0]) * (box[3]-box[1])

    w, h = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return float(w*h / max(1, area(a) + area(b) - w*h))


def _chest(box):
    x, y, right, bottom = box
    return np.array([(x+right)/2, y + .28*(bottom-y)])


def _project(start, end, tid):
    """Track torso features in the source. Competing centres include bystanders."""
    import cv2

    image, boxes = start
    target, other = end
    x, y, right, bottom = boxes[tid]
    w, h = right-x, bottom-y
    mask = np.zeros(image.shape, np.uint8)
    mask[int(y):int(y+.54*h), int(x+.15*w):int(right-.15*w)] = 255
    yy, xx = np.nonzero(mask)
    points = np.column_stack((xx, yy))
    centre = _chest(boxes[tid])
    distance = np.linalg.norm(points-centre, axis=1)
    for key, box in boxes.items():
        if key != tid:
            contested = np.linalg.norm(points-_chest(box), axis=1) < distance+3
            mask[yy[contested], xx[contested]] = 0
    p = cv2.goodFeaturesToTrack(image, 20, .03, 3, mask=mask, blockSize=3)
    if p is None or len(p) < 6:
        return None
    params = dict(winSize=(11, 11), maxLevel=2)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(image, target, p, None, **params)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(target, image, q, None, **params)
    valid = (ok & returned).ravel().astype(bool) & (np.linalg.norm(back-p, axis=2).ravel() <= 1.5)
    if valid.sum() < 6 or valid.sum()*2 <= len(p):
        return None
    predicted = centre + np.median((q[valid]-p[valid]).reshape(-1, 2), axis=0)
    errors = {key: float(np.linalg.norm(predicted-_chest(box))) for key, box in other.items()}
    own = errors.pop(tid)
    rival = min(errors.values())
    if own <= .15*h and rival-own >= .08*h:
        return int(valid.sum()), own, rival


def _motion(window, ids):
    import cv2

    # Use the same crop on every frame so that camera motion is preserved.
    boxes = [{t["track_id"]: np.asarray(t["xyxy"]) for t in row["tracks"]} for _, row, _ in window]
    pair = np.array([frame[tid] for frame in boxes for tid in ids])
    pad = max(pair[:, 3]-pair[:, 1])
    left, top = np.maximum(0, pair[:, :2].min(0)-pad).astype(int)
    right, bottom = (pair[:, 2:].max(0)+pad).astype(int)
    offset = np.array([left, top, left, top])
    crops = [(cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY),
              {key: box-offset for key, box in tracks.items()})
             for (image, _, _), tracks in zip(window, boxes)]
    checks = []
    for a, b in pairwise(crops):
        for start, end in ((a, b), (b, a)):
            for tid in ids:
                result = _project(start, end, tid)
                if result is None:
                    return None
                checks.append(result)
    return dict(checks=len(checks), min_features=min(n for n, _, _ in checks),
                max_error_px=round(max(d for _, d, _ in checks), 2),
                min_rival_error_px=round(min(d for _, _, d in checks), 2))


def _review(event, window, colour):
    """Require a documented merge, independent observations, distinct kits and consistent motion."""
    ids = (event["from_id"], event["to_id"])
    wanted = set(ids)
    kits = [window[0][2].get(tid) for tid in ids]
    if len({row["camera"]["segment"] for _, row, _ in window}) != 1:
        return "camera_cut"
    if set(kits) != {"white", "lime"}:
        return "indistinct_kits"
    merges = []
    for i, (image, row, colours) in enumerate(window):
        people = [t for t in row["tracks"] if t["track_id"] in wanted]
        if len(people) != 2 or {t["track_id"] for t in people} != wanted:
            return "missing_or_duplicate_track"
        if any(t.get("association") not in ("primary", "contact") or t.get("conf", 0) < .4
               or t.get("frame_class") != "player" for t in people):
            return "weak_observation"
        for t in people:
            x, y, right, bottom = t["xyxy"]
            if not (0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
                return "invalid_box"
        if any(wanted.intersection(s["candidates"]) for s in row.get("shared_boxes", ())):
            return "unresolved_group"
        if [colours.get(tid) for tid in ids] != kits:
            return "kit_changed_or_unclear"
        if i == 0 or i == len(window)-1:
            continue
        index = event["detection_indices"][i-1]
        box = row["detections"][index]["xyxy"]
        if i == 1 or i == len(window)-2:
            if colour(image, box) != kits[0 if i == 1 else 1]:
                return "unclear_detector_endpoint"
            continue
        split = any(set(s["candidates"]) == wanted and set(d["candidates"]) == wanted
                    and d["detection_index"] == index
                    for s in row.get("contact_splits", ()) for d in s.get("original_shared", ()))
        overlaps = {str(t["track_id"]): _overlap(box, t["xyxy"]) for t in people}
        if not split or min(overlaps.values()) < .50 or any(t["association"] != "contact" for t in people):
            return "unverified_merge"
        merges.append(dict(frame=row["frame"], iou={k: round(v, 3) for k, v in overlaps.items()}))
    motion = _motion(window, ids)
    if not motion:
        return "motion_inconclusive"
    event.update(verdict="likely_detector_crossover", merges=merges, motion=motion,
                 kits=dict(zip(map(str, ids), kits)), window=[window[0][1]["frame"], window[-1][1]["frame"]])
    return "merged_box_changed_kit_both_tracks_continued"


class SwitchReview:
    """Only retain pixels near flags. Also watch for reciprocal swaps missed by detector links."""

    def __init__(self, events, colour):
        self.events = [dict(e) for e in events]
        self.colour = colour
        self.exchanges = []
        self.previous = None
        self.due = defaultdict(list)
        self.needed = set()
        self.buffer = deque(maxlen=6)  # Two endpoints, up to two missing links, two context frames.
        for event in self.events:
            if event["end"] > event["start"] + 1:
                event["reason"] = "incomplete_window"
                self.due[event["end"]+1].append(event)
                self.needed.update(range(event["start"]-1, event["end"]+2))

    def observe(self, frame, row, colours):
        index, shot = row["frame"], row["camera"]["segment"]
        pairs = {tuple(sorted(s["candidates"])) for s in row.get("contact_splits", ())
                 if len(s["candidates"]) == 2}
        if self.previous and self.previous[:2] == (index-1, shot):
            _, _, old, previous_pairs = self.previous
            for a, b in sorted(pairs | previous_pairs):
                if {old.get(a), old.get(b)} == {"lime", "white"} and (
                        old[a], old[b]) == (colours.get(b), colours.get(a)):
                    self.exchanges.append(dict(frame=index, ids=[a, b]))
        self.previous = index, shot, colours, pairs
        if index not in self.needed:
            self.buffer.clear()
            return
        self.buffer.append((frame, row, colours))
        for event in self.due.get(index, ()):
            start = event["start"]-1
            window = [entry for entry in self.buffer if entry[1]["frame"] >= start]
            if [r["frame"] for _, r, _ in window] == list(range(start, index+1)):
                event["reason"] = _review(event, window, self.colour)

    def result(self):
        return summarize_flags(self.events, self.exchanges)
