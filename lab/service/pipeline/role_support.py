"""Check role evidence across gaps without joining identities or filling missing frames."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict, deque

import numpy as np

from .camera import _apply


class RoleEndpoints:
    """Retain bounded, in-memory appearance evidence at both ends of a track."""

    def __init__(self):
        self.start = self.end = None
        self.early = []
        self.late = deque(maxlen=5)

    def observe(self, frame, box, feature=None, shirt=None):
        self.end = (frame, box)
        if self.start is None:
            self.start = self.end
        if feature is not None and shirt is not None and np.linalg.norm(feature) > 1e-8:
            sample = (feature.copy(), shirt)
            if len(self.early) < self.late.maxlen:
                self.early.append(sample)
            self.late.append(sample)


def _compatible(left, right, camera, appearance_limit):
    first, a = left.end
    last, b = right.start
    if camera.segment[first] != camera.segment[last] or not left.late or not right.early:
        return False
    # Compare both endpoints in the later view. A gap with no camera solution
    # cannot establish local continuity.
    transform = camera.from_reference(last)
    if transform is None:
        return False
    x = (a[0] + a[2]) / 2
    top, foot = _apply(transform @ camera.matrix[first], [[x, a[1]], [x, a[3]]])
    height = b[3] - b[1]
    if not .8 * height <= np.linalg.norm(foot - top) <= 1.25 * height:
        return False
    if np.linalg.norm(foot - [(b[0] + b[2]) / 2, b[3]]) > .5 * height:
        return False

    def signature(samples):
        features, shirts = zip(*samples)
        v = np.mean(features, axis=0)
        return v / max(np.linalg.norm(v), 1e-8), np.median(shirts, axis=0)

    u, c = signature(left.late)
    v, d = signature(right.early)
    return 1 - u @ v <= min(.15, appearance_limit) and np.linalg.norm(c - d) <= 15


def referee_support(endpoints, votes, camera, fps, appearance_limit):
    """Return supporting official IDs for mixed groups of disjoint, nearby fragments."""
    if not endpoints:
        return {}
    max_gap = round(3 * fps)
    invalid = np.r_[0, np.cumsum(~camera.usable)]
    ends = sorted((e.end[0], tid) for tid, e in endpoints.items())
    links = defaultdict(set)
    officials = {tid for tid in endpoints if votes[tid].resolve()[0] == "referee"}
    for tid, current in endpoints.items():
        start = current.start[0]
        for i in range(bisect_left(ends, (start - max_gap,)), bisect_left(ends, (start,))):
            end, prev = ends[i]
            if (tid not in officials and prev not in officials) or invalid[start+1] != invalid[end]:
                continue
            if _compatible(endpoints[prev], current, camera, appearance_limit):
                links[tid].add(prev)
                links[prev].add(tid)

    result = {}
    visited = set()
    for tid in links:
        if tid in visited:
            continue
        group, pending = set(), {tid}
        while pending:
            current = pending.pop()
            group.add(current)
            pending.update(links[current] - group)
        visited.update(group)
        refs = group & officials
        if len(refs) < 2 or not group - refs:
            continue
        chain = sorted(group, key=lambda k: endpoints[k].start[0])
        # Reject the whole group on a competing return or an unsupported handoff.
        if any(endpoints[a].end[0] >= endpoints[b].start[0] or b not in links[a]
               for a, b in zip(chain, chain[1:])):
            continue
        if any(votes[k].primary["goalkeeper"] for k in group):
            continue
        n = sum(votes[k].primary["referee"] for k in refs)
        if n < round(fps) or 3 * n < sum(sum(votes[k].primary.values()) for k in group):
            continue
        for k in group - refs:
            result[k] = sorted(refs)
    return result
