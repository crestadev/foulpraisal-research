"""Automatic single-stream proposals from frozen V7c. All times are relative to the first video frame."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from statistics import median

import cv2
import numpy as np

from . import foul

# Original candidate extractor cadence. Additional review filters are engineering defaults, not fitted parameters.
WINDOW_S = 3.0
STRIDE_S = 1.5
MAX_GAP_S = 0.5
CONTEXT_S = 15.0
MIN_LIFT = 0.10
SEPARATION_S = 6.0
EPS = 1e-6
RULE = dict(window_s=WINDOW_S, stride_s=STRIDE_S, gap_s=MAX_GAP_S, threshold=foul.THRESHOLD,
            context_s=CONTEXT_S, min_context=2, min_lift=MIN_LIFT, separation_s=SEPARATION_S)


def plan(timeline):
    """Cover each continuous span, end-align a final window, and account for every skipped frame."""
    t = timeline.t
    cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S + EPS) + 1
    gaps = [dict(after_frame=int(i - 1), from_s=float(t[i - 1]), to_s=float(t[i])) for i in cuts]
    bounds = [0, *cuts.tolist(), len(t)]
    rows, skipped = [], []
    covered = np.zeros(len(t), dtype=bool)
    for segment, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        if hi - lo < foul.FRAMES:
            continue
        stop = float(t[hi - 1] + np.median(np.diff(t[lo:hi])))
        start = float(t[lo])
        final = max(start, stop - WINDOW_S)
        while True:
            first = max(lo, int(np.searchsorted(t, start - EPS)))
            limit = min(hi, int(np.searchsorted(t, start + WINDOW_S - EPS)))
            if start >= final - EPS:
                limit = hi
            if limit - first >= foul.FRAMES:
                if limit - first > foul.MAX_WINDOW:
                    raise ValueError("Too many frames per window. Use a lower frame rate export.")
                end = limit - 1
                if not rows or (first, end) != (rows[-1]["start"], rows[-1]["end"]):
                    end_s = float(t[limit]) if limit < hi else stop
                    rows.append(dict(index=len(rows), segment=segment, start=first, end=end, start_s=float(t[first]),
                                     end_s=end_s, time_s=(float(t[first]) + end_s) / 2,
                                     samples=foul.sample_indices(first, end)))
                    covered[first:limit] = True
            if start >= final - EPS:
                break
            start = min(start + STRIDE_S, final)
    for a, b in zip(bounds, bounds[1:]):
        # Break at timestamp gaps even if both adjacent spans were too short.
        changes = np.flatnonzero(np.diff(np.r_[False, ~covered[a:b], False])).reshape(-1, 2)
        skipped.extend(dict(start=a + int(i), end=a + int(j) - 1) for i, j in changes)
    if not rows:
        raise ValueError("No usable window. Supply at least 16 frames within a continuous three-second span.")
    coverage = dict(frames=timeline.n, covered_frames=int(covered.sum()), skipped=skipped, gaps=gaps,
                    duration_s=timeline.duration_s, irregular=timeline.irregular, warnings=list(timeline.warnings))
    return rows, coverage


def clips(path, windows, control):
    """Decode forward once. Retain sampled pixels only until the last overlapping window uses them."""
    needed = {i for row in windows for i in row["samples"]}
    frames = {}
    cap = cv2.VideoCapture(str(path))
    cursor = 0
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open the match video.")
        for row in windows:
            frames = {i: rgb for i, rgb in frames.items() if i >= row["start"]}
            while cursor <= row["end"]:
                control.check()
                if not cap.grab():
                    raise ValueError(f"Video ended unexpectedly at frame {cursor}. Scan incomplete.")
                if cursor in needed:
                    ok, bgr = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {cursor}. Scan incomplete.")
                    frames[cursor] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (foul.SIZE, foul.SIZE),
                                                interpolation=cv2.INTER_LINEAR)
                cursor += 1
            yield np.stack([frames[i] for i in row["samples"]])
    finally:
        cap.release()


def score_windows(model, path, windows, control):
    import torch
    from contextlib import closing

    total = len(windows)
    control.report("scan_windows", 0, total)
    with torch.inference_mode(), closing(clips(path, windows, control)) as source:
        for i, (row, rgb) in enumerate(zip(windows, source, strict=True)):
            control.check()
            result = foul.score([model.feature(rgb)], model.heads)
            row.update(foul_score=result["foul_score"], foul_votes=result["foul_votes"], heads=result["heads"])
            control.report("scan_windows", i + 1, total)
    control.check()


def select_peaks(rows, synthetic=False):
    """Local contrast prevents a uniformly high clip score from flooding the review queue.

    Use non-overlapping neighbours from the same contiguous span. Resolve equal peaks in favour of the
    earlier window and suppress close duplicates strongest-first, without merging long chains of windows.
    """
    times = [row["time_s"] for row in rows]
    eligible = []
    for row in rows:
        when, score = row["time_s"], row["foul_score"]
        left = bisect_left(times, when - CONTEXT_S - EPS)
        right = bisect_right(times, when + CONTEXT_S + EPS)
        nearby = [r for r in rows[left:right] if r["segment"] == row["segment"]]
        background = [r["foul_score"] for r in nearby if r["end"] < row["start"] or r["start"] > row["end"]]
        baseline = median(background) if len(background) >= RULE["min_context"] else None
        lift = score - baseline if baseline is not None else None
        row.update(baseline=baseline, lift=lift, rank=None)
        if synthetic:
            row.update(reason="synthetic", foul_votes=None)
        elif score < foul.THRESHOLD:
            row["reason"] = "below_threshold"
        elif lift is None:
            row["reason"] = "insufficient_context"
        elif lift + EPS < MIN_LIFT:
            row["reason"] = "low_contrast"
        elif any((r["foul_score"], -r["index"]) > (score, -row["index"]) for r in nearby
                 if abs(r["time_s"] - when) <= WINDOW_S + EPS):
            row["reason"] = "not_peak"
        else:
            eligible.append(row)
    selected = []
    for row in sorted(eligible, key=lambda r: (-r["foul_score"], -r["lift"], r["index"])):
        when = row["time_s"]
        left = bisect_left(times, when - SEPARATION_S - EPS)
        right = bisect_right(times, when + SEPARATION_S + EPS)
        if any(r["rank"] and r["segment"] == row["segment"] for r in rows[left:right]):
            row["reason"] = "nearby_peak"
        else:
            selected.append(row["index"])
            row.update(reason="candidate", rank=len(selected))
    return selected
