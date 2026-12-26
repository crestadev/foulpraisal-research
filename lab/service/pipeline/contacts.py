"""Resolve a merged player detection with two actual detections at a larger input scale.

The full-frame tracker remains the source of IDs. A crop can supply observations for
an existing pair, never start a track or teach the tracker from an occluded crop.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import stages as st
from .tracking import shirt_chroma


def _centre(box):
    return (box[:2] + box[2:]) * .5


def _height(box):
    return box[3] - box[1]


def _window(image, box, scale):
    """Stabilise the crop origin across small box jitter."""
    height, width = image.shape[:2]
    w, h = int(width / scale), int(height / scale)
    cx, cy = _centre(box)
    x = max(0, min(width-w, 64 * round(cx / 64) - w//2))
    y = max(0, min(height-h, 64 * round(cy / 64) - h//2))
    return x, y, x+w, y+h


@dataclass
class _Pair:
    """The same track references and competing boxes apply to every crop of this frame."""
    ids: tuple
    anchor: np.ndarray
    members: list
    kits: np.ndarray
    others: list


@dataclass
class Split:
    ids: tuple
    window: tuple
    observations: list
    confirmed: bool = False
    mirror: dict | None = None

    def agrees(self, other):
        # Each ID needs a nearby detection in both frames, in the same order by ID.
        for a, b in zip(self.observations, other.observations, strict=True):
            x, y = np.array(a["xyxy"]), np.array(b["xyxy"])
            if np.linalg.norm(_centre(x) - _centre(y)) > .35 * min(_height(x), _height(y)):
                return False
        return True

    def apply(self, row):
        old = [t for t in row["tracks"] if t["track_id"] in self.ids]
        shared = [s for s in row["shared_boxes"] if tuple(s["candidates"]) == self.ids]
        # Retain the original assignments and detector references for an exact audit.
        evidence = dict(candidates=list(self.ids), window=self.window, original_tracks=old, original_shared=shared)
        if self.mirror:
            evidence["mirror"] = self.mirror
        row.setdefault("contact_splits", []).append(evidence)
        row["shared_boxes"] = [s for s in row["shared_boxes"] if s not in shared]
        row["tracks"] = [t for t in row["tracks"] if t["track_id"] not in self.ids] + self.observations
        row["tracks"].sort(key=lambda t: t["track_id"])


class ContactResolver:
    """Keep one pending row of metadata so isolated one-frame splits are rejected."""

    def __init__(self, detector, embedder, threshold, app_limit):
        self.detector, self.embedder = detector, embedder
        self.threshold, self.app_limit = threshold, min(.30, app_limit)
        self.pending, self.splits = None, {}
        self.stats = dict(scale=2, retry_scale=1.5, confidence=threshold, appearance_limit=self.app_limit,
                          windows=0, retries=0, mirror_retries=0, mirror_confirmed=0,
                          proposed=0, confirmed=0, added_observations=0)

    def _propose(self, image, row, ids, anchor, tracks):
        members = [tracks.get(k) for k in ids]
        if any(t is None or t.role != st.PLAYER or t.smooth_feat is None or len(t.shirts) < 4 for t in members):
            return None
        kits = np.array([np.median(t.shirts, axis=0) for t in members])
        if np.linalg.norm(kits[0] - kits[1]) < 24:
            return None
        others = [row["detections"][o["detection_index"]]["xyxy"] for o in row["tracks"]
                  if o["track_id"] not in ids]
        pair = _Pair(ids, anchor, members, kits, others)
        window = _window(image, anchor, self.stats["scale"])
        hits, short = self._candidates(image, window, pair)
        split = self._match_pair(image, window, pair, hits)
        # A small change in crop scale can lose a player for a frame. Try a wider
        # field only to continue an existing pair. All acceptance gates still apply.
        if (split is None and ids in self.splits and self.pending["frame"] + 1 == row["frame"]
                and self.pending["camera"]["segment"] == row["camera"]["segment"]):
            self.stats["retries"] += 1
            wider = _window(image, anchor, self.stats["retry_scale"])
            retry, _ = self._candidates(image, wider, pair)
            split = self._match_pair(image, wider, pair, retry)
            if split is None and self.splits[ids].confirmed:
                split = self._retry_partial(image, window, wider, pair, hits, short)
        return split

    def _candidates(self, image, window, pair, *, mirrored=False):
        anchor = pair.anchor
        left, top, right, bottom = window
        tile = image[top:bottom, left:right]
        hits = self.detector.detect(np.ascontiguousarray(tile[:, ::-1]) if mirrored else tile)
        self.stats["windows"] += 1
        candidates, short = [[], []], [[], []]
        for local, score, role in zip(*hits, strict=True):
            if role != st.PLAYER or not np.isfinite(score) or score < self.threshold:
                continue
            if min(*local[:2], tile.shape[1]-local[2], tile.shape[0]-local[3]) <= 1:
                continue
            if mirrored:
                # xyxy boundaries are continuous. Undo the flip before measuring
                # position, kit colour or appearance on the original pixels.
                local = local.copy()
                local[[0, 2]] = tile.shape[1] - local[[2, 0]]
            box = local + np.float32([left, top, left, top])
            if _height(box) > 1.35*_height(anchor) or st.iou(box, anchor) < .15:
                continue
            # A third player with a separate detection cannot fill in for the missing player.
            if any(st.iou(box, other) > .35 for other in pair.others):
                continue
            x, y, r, b = np.rint(box).astype(int)
            colour = shirt_chroma(image[y:b, x:r])
            if colour is None:
                continue
            distances = np.linalg.norm(pair.kits - colour, axis=1)
            i = int(distances.argmin())
            if distances[i] > 20 or distances[i] + 10 > distances[1-i]:
                continue
            if np.linalg.norm(_centre(box) - _centre(pair.members[i].tlbr)) > .45*_height(anchor):
                continue
            # A short box is corroborating evidence only. It cannot be emitted.
            target = short if _height(box) < .65*_height(anchor) else candidates
            target[i].append((box, float(score), float(distances[i])))
        return candidates, short

    def _retry_partial(self, image, window, wider, pair, hits, short):
        """Complete one truncated detection while keeping the other player's original box."""
        if sorted(map(len, hits)) != [0, 1]:
            return None
        i = 0 if not hits[0] else 1
        if len(short[i]) != 1:
            return None
        self.stats["mirror_retries"] += 1
        mirrored, _ = self._candidates(image, wider, pair, mirrored=True)
        if len(mirrored[i]) != 1:
            return None
        partial, score, _ = short[i][0]
        box = mirrored[i][0][0]
        # A visible upper body must line up with the top of the new detection.
        # Never extend a partial by guessing the location of the feet.
        intersection = np.minimum(partial[2:], box[2:]) - np.maximum(partial[:2], box[:2])
        coverage = np.maximum(intersection, 0).prod() / (partial[2:] - partial[:2]).prod()
        if (coverage < .80 or _height(partial) < .50*_height(box)
                or abs(partial[1] - box[1]) > .10*_height(box)):
            return None
        combined = hits.copy()
        combined[i] = mirrored[i]
        split = self._match_pair(image, window, pair, combined)
        if split is None or not self.splits[pair.ids].agrees(split):
            return None
        split.mirror = dict(track_id=pair.ids[i], window=wider, partial_xyxy=[round(float(v), 1) for v in partial],
                            partial_conf=round(score, 4), coverage=round(float(coverage), 4))
        return split

    def _match_pair(self, image, window, pair, candidates):
        if any(len(candidates[i]) != 1 for i in (0, 1)):
            return None
        hits = [candidates[i][0] for i in (0, 1)]
        a, b = boxes = np.array([item[0] for item in hits])
        if st.iou(a, b) > .50 or np.linalg.norm(_centre(a) - _centre(b)) < .15*min(_height(a), _height(b)):
            return None
        features = self.embedder.embed(image, boxes)
        observations = []
        for track, feature, (box, score, colour_distance) in zip(pair.members, features, hits, strict=True):
            norm = np.linalg.norm(feature)
            if not np.isfinite(norm) or norm < 1e-8:
                return None
            cosine = float(track.smooth_feat @ (feature / norm))
            if not np.isfinite(cosine) or 1-cosine > self.app_limit:
                return None
            observations.append(dict(track_id=int(track.track_id), frame_class="player", association="contact",
                                     detection_index=None, conf=round(score, 4), xyxy=[round(float(v), 1) for v in box],
                                     iou=round(float(st.iou(track.tlbr, box)), 4), appearance_cosine=round(cosine, 4),
                                     colour_distance=round(colour_distance, 2)))
        return Split(pair.ids, window, observations)

    def proposals(self, row, image, active):
        if not row["shared_boxes"]:
            return {}
        groups = defaultdict(list)
        for item in row["shared_boxes"]:
            groups[tuple(item["candidates"])].append(row["detections"][item["detection_index"]]["xyxy"])
        tracks = {t.track_id: t for t in active if t.is_activated}
        result = {}
        for ids, boxes in groups.items():
            if len(ids) != 2 or any(set(ids).intersection(other) for other in groups if ids != other):
                continue
            rects = np.asarray(boxes)
            anchor = np.r_[rects[:, :2].min(axis=0), rects[:, 2:].max(axis=0)]
            split = self._propose(image, row, ids, anchor, tracks)
            if split:
                result[ids] = split
        self.stats["proposed"] += len(result)
        return result

    def advance(self, row=None, proposals=None):
        """Return the preceding frame, with only temporally supported proposals applied."""
        previous, proposals = self.pending, proposals or {}
        if previous is not None:
            continuous = (row is not None and previous["frame"] + 1 == row["frame"]
                          and previous["camera"]["segment"] == row["camera"]["segment"])
            for ids, split in self.splits.items():
                if continuous and ids in proposals and split.agrees(proposals[ids]):
                    split.confirmed = proposals[ids].confirmed = True
                if split.confirmed:
                    count = len(previous["tracks"])
                    split.apply(previous)
                    self.stats["added_observations"] += len(previous["tracks"]) - count
                    self.stats["confirmed"] += 1
                    self.stats["mirror_confirmed"] += int(split.mirror is not None)
        self.pending, self.splits = row, proposals
        return previous
