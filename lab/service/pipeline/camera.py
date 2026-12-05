"""Cumulative translation-only camera compensation from background features.

For each frame a static world point at reference position q appears at q + offset[t]. Pairwise motion is measured with
forward-backward checked Lucas-Kanade tracks, a similarity RANSAC fit rejects moving players, and the translation is the median
of the inlier flow. Offsets are chained from the last trusted frame, so a short failure is bridged by matching against the
last good frame instead of being silently set to zero.

A motion is suppressed only when it is statistically indistinguishable from zero (3 standard errors), not below a fixed pixel size.
The model is translation only. Zoom, rotation and strong perspective change break it, so they end the calibrated segment.
A segment never inherits the calibration of an earlier one: cuts, zoom and unrecoverable tracking loss start a new segment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

REFERENCE = "reference"
OK = "ok"
INSUFFICIENT_FEATURES = "insufficient_features"
INCONSISTENT_MOTION = "inconsistent_motion"
LOST_TRACKING = "lost_tracking"
CAMERA_CUT = "camera_cut"
ZOOM_OR_PERSPECTIVE = "zoom_or_perspective"
UNCERTAINTY_EXCEEDED = "uncertainty_exceeded"
USABLE_STATES = {REFERENCE, OK}


@dataclass(frozen=True)
class CameraConfig:
    max_corners: int = 500
    min_features: int = 25
    min_inlier_ratio: float = 0.5
    fb_error_px: float = 0.3
    ransac_px: float = 1.0
    max_residual_px: float = 1.0        # RMS misfit of the translation model on inlier features
    position_budget_px: float = 2.0     # error tolerated at the frame corner from unmodelled zoom or rotation
    max_uncertainty_px: float = 3.0     # cumulative 1-sigma position uncertainty after which the segment ends
    lk_precision_px: float = 0.02       # assumed per-step tracking precision floor
    significance: float = 3.0
    cut_hist_distance: float = 0.35
    cut_tracked_fraction: float = 0.10
    max_gap_frames: int = 25
    box_padding: float = 0.10


@dataclass
class CameraMotion:
    offset: np.ndarray            # (T, 2) pixels relative to the first frame of the frame's segment, NaN when unknown
    state: list
    events: list                  # reason a segment started on this frame, else None
    segment: np.ndarray
    confidence: np.ndarray
    inliers: np.ndarray
    uncertainty_px: np.ndarray
    segments: list = field(default_factory=list)

    @property
    def usable(self):
        return np.array([s in USABLE_STATES for s in self.state]) & np.isfinite(self.offset).all(axis=1)

    def to_reference(self, frame, point):
        return np.asarray(point, float) - self.offset[frame]

    def state_counts(self):
        return {s: self.state.count(s) for s in sorted(set(self.state))}

    @staticmethod
    def static(n):
        return CameraMotion(np.zeros((n, 2)), [REFERENCE] + [OK] * (n - 1), [None] * n, np.zeros(n, int), np.ones(n), np.full(n, 999),
                            np.zeros(n), [dict(id=0, start=0, end=n - 1, started_by="start", calibration_valid=True)])


def _hist(gray):
    h = cv2.calcHist([cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)], [0], None, [32], [0, 256])
    return cv2.normalize(h, h, 1, 0, cv2.NORM_L1)


def _mask(shape, boxes, pad):
    m = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes or ():
        px, py = pad * (x2 - x1), pad * (y2 - y1)
        m[max(0, int(y1 - py)):max(0, int(y2 + py)), max(0, int(x1 - px)):max(0, int(x2 + px))] = 0
    return m


def _features(gray, boxes, cfg):
    """Corners are taken per grid cell so a highly textured region, such as a player, cannot outnumber the background."""
    mask, (h, w) = _mask(gray.shape, boxes, cfg.box_padding), gray.shape
    rows, cols = 6, 8
    per_cell = max(1, cfg.max_corners // (rows * cols))
    found = []
    for r in range(rows):
        for c in range(cols):
            y0, y1, x0, x1 = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
            pts = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], per_cell, 0.01, 8, mask=mask[y0:y1, x0:x1], blockSize=7)
            if pts is not None:
                found.append(pts + np.float32([x0, y0]))
    return np.concatenate(found).astype(np.float32) if found else None


def _measure(a_gray, a_boxes, gray, boxes, cfg):
    p0 = _features(a_gray, a_boxes, cfg)
    if p0 is None:
        return dict(n0=0)
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(a_gray, gray, p0, None, **lk)
    back, s0, _ = cv2.calcOpticalFlowPyrLK(gray, a_gray, p1, None, **lk)
    keep = (s1.ravel() == 1) & (s0.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < cfg.fb_error_px)
    p0, p1 = p0[keep].reshape(-1, 2), p1[keep].reshape(-1, 2)
    h, w = gray.shape
    ok = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
    if len(boxes or ()):
        ok &= _mask(gray.shape, boxes, cfg.box_padding)[np.clip(p1[:, 1].astype(int), 0, h - 1), np.clip(p1[:, 0].astype(int), 0, w - 1)] > 0
    p0, p1 = p0[ok], p1[ok]
    out = dict(n0=len(keep), kept=len(p0), tracked_fraction=len(p0) / max(len(keep), 1), inliers=0, ratio=0.0)
    if len(p0) < cfg.min_features:
        return out
    A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_px, maxIters=2000, confidence=0.99)
    if A is None or inl is None or inl.sum() < 3:
        return out
    inl = inl.ravel().astype(bool)
    flow = (p1 - p0)[inl]
    d = np.median(flow, axis=0)
    res = flow - d
    mad = 1.4826 * np.median(np.abs(res), axis=0)
    se = mad / np.sqrt(inl.sum())
    out.update(inliers=int(inl.sum()), ratio=float(inl.mean()), d=d, se=se, resid_rms=float(np.sqrt((res ** 2).sum(1).mean())),
               log_scale=float(np.log(np.hypot(A[0, 0], A[1, 0]))), rotation=float(np.arctan2(A[1, 0], A[0, 0])))
    return out


def _motion_generator(config):
    """Push-driven: send (frame, boxes) pairs and receive the latest per-frame record; send None to finish."""
    cfg = config
    offsets, states, events, segs, conf, inl_n, unc = [], [], [], [], [], [], []
    segments = []
    anchor, gap, prev_hist, r_max = None, 0, None, None

    def start(t, gray, boxes, event):
        nonlocal anchor, gap
        if segments:
            segments[-1]["end"] = t - 1
        segments.append(dict(id=len(segments), start=t, end=None, started_by=event, calibration_valid=not segments))
        anchor = dict(gray=gray, boxes=boxes, offset=np.zeros(2), log_scale=0.0, rot=0.0, var=0.0)
        gap = 0
        offsets.append([0.0, 0.0]); states.append(REFERENCE); events.append(event); conf.append(1.0); inl_n.append(0); unc.append(0.0)
        segs.append(segments[-1]["id"])

    def fail(state, seg_id, n=0):
        offsets.append([np.nan, np.nan]); states.append(state); events.append(None); conf.append(0.0); inl_n.append(n); unc.append(np.nan)
        segs.append(seg_id)

    t = -1
    while True:
        item = yield (None if not states else dict(offset=offsets[-1], state=states[-1], event=events[-1], segment=segs[-1],
                                                   confidence=conf[-1], inliers=inl_n[-1], uncertainty=unc[-1]))
        if item is None:
            break
        frame, boxes = item
        t += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if r_max is None:
            r_max = 0.5 * float(np.hypot(*gray.shape[::-1]))
        hist = _hist(gray)
        hist_distance = 0.0 if prev_hist is None else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        prev_hist = hist
        textured = (lambda f: f is not None and len(f) >= cfg.min_features)(_features(gray, boxes, cfg))
        seg_id = segments[-1]["id"] if segments else -1
        if anchor is None:
            if textured:
                start(t, gray, boxes, "start" if not segments else LOST_TRACKING)
            else:
                fail(INSUFFICIENT_FEATURES, seg_id)
            continue
        if not textured:
            gap += 1
            if gap > cfg.max_gap_frames:
                anchor = None
            fail(INSUFFICIENT_FEATURES if anchor is not None else LOST_TRACKING, seg_id)
            continue
        m = _measure(anchor["gray"], anchor["boxes"], gray, boxes, cfg)
        if m.get("tracked_fraction", 0.0) < cfg.cut_tracked_fraction or (hist_distance > cfg.cut_hist_distance and m["ratio"] < cfg.min_inlier_ratio):
            start(t, gray, boxes, CAMERA_CUT)
            continue
        problem = None
        if m["kept"] < cfg.min_features or m["inliers"] < cfg.min_features:
            problem = INSUFFICIENT_FEATURES
        elif m["ratio"] < cfg.min_inlier_ratio:
            problem = INCONSISTENT_MOTION
        if problem:
            gap += 1
            if gap > cfg.max_gap_frames:
                anchor = None
            fail(problem if anchor is not None else LOST_TRACKING, seg_id, m.get("inliers", 0))
            continue
        log_scale, rot = anchor["log_scale"] + m["log_scale"], anchor["rot"] + m["rotation"]
        if m["resid_rms"] > cfg.max_residual_px or r_max * (abs(np.expm1(log_scale)) + abs(rot)) > cfg.position_budget_px:
            start(t, gray, boxes, ZOOM_OR_PERSPECTIVE)
            continue
        d = np.where(np.abs(m["d"]) < cfg.significance * m["se"], 0.0, m["d"])
        var = anchor["var"] + float((m["se"] ** 2).sum()) + cfg.lk_precision_px ** 2 * max(gap + 1, 1)
        if np.sqrt(var) > cfg.max_uncertainty_px:
            start(t, gray, boxes, UNCERTAINTY_EXCEEDED)
            continue
        new_offset = anchor["offset"] + d
        anchor = dict(gray=gray, boxes=boxes, offset=new_offset, log_scale=log_scale, rot=rot, var=var)
        gap = 0
        sigma = float(np.sqrt(var))
        offsets.append(new_offset.tolist()); states.append(OK); events.append(None); segs.append(segments[-1]["id"]); inl_n.append(m["inliers"])
        unc.append(sigma)
        conf.append(float(max(0.0, min(1.0, m["inliers"] / 100, m["ratio"], 1 - sigma / cfg.max_uncertainty_px))))
    if segments:
        segments[-1]["end"] = len(states) - 1
    return CameraMotion(np.array(offsets, float).reshape(-1, 2), states, events, np.array(segs, int), np.array(conf), np.array(inl_n),
                        np.array(unc, float), segments)


class CameraTracker:
    """Frame-by-frame camera estimation with bounded state: only the anchor frame and the per-frame scalars are kept."""

    def __init__(self, config=CameraConfig()):
        self._generator = _motion_generator(config)
        next(self._generator)

    def update(self, frame, boxes=None):
        """Returns the record of this frame: offset, state, event, segment, confidence, inliers, uncertainty."""
        return self._generator.send((frame, boxes))

    def finish(self):
        try:
            self._generator.send(None)
        except StopIteration as done:
            return done.value


def estimate_camera_motion(frames, exclude_boxes=None, config=CameraConfig()):
    """frames: iterable of BGR or gray images. exclude_boxes: optional per-frame lists of (x1, y1, x2, y2) player boxes."""
    tracker = CameraTracker(config)
    for t, frame in enumerate(frames):
        tracker.update(frame, exclude_boxes[t] if exclude_boxes is not None and t < len(exclude_boxes) else None)
    return tracker.finish()
