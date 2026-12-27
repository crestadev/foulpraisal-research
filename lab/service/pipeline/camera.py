"""Per-shot camera registration by chained planar homographies.

Every frame of a shot gets a 3x3 matrix that maps its image coordinates to the image coordinates of the shot's first frame, the
reference. A broadcast camera pans, tilts and zooms from a fixed position, so the static scene moves between two frames by a
homography. A camera that only shifts the image is the special case of a translation.

Frames are registered against a keyframe, not against the previous frame, so a camera that does not move accumulates no drift. The
keyframe is warped by the predicted motion before Lucas-Kanade tracking, which takes zoom and perspective change out of the patches.
A new keyframe is taken when the view has moved on, so the chain grows by one hop per keyframe, not per frame.

A registration is accepted only when enough background features agree with one homography, when they are a large enough share of the
keyframe features expected in view, when they are spread over the frame cells where features were expected (on-screen graphics do not
move with the scene and would otherwise carry a false solution), and when the fit is tight. Its precision is measured, not assumed: the
inliers are split into two halves, each half is fitted alone, and half of their RMS disagreement over a grid covering the frame is the
standard error of the full fit. These errors accumulate along the keyframe chain, and frames beyond the budget are unusable.

A shot ends when the keyframe can no longer be matched while consecutive frames agree with each other, or when registration has been
lost for too long. The start of the next shot is labelled by what was observed, not by a guessed cause: camera_cut when registration
stopped between two consecutive frames and a consistent view followed at once, lost_tracking when it was lost for longer first. A shot
never inherits the calibration of an earlier one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .touchline import EdgeMapping

REFERENCE = "reference"
OK = "ok"
INSUFFICIENT_FEATURES = "insufficient_features"
INCONSISTENT_MOTION = "inconsistent_motion"
LOST_TRACKING = "lost_tracking"
CAMERA_CUT = "camera_cut"
UNCERTAINTY_EXCEEDED = "uncertainty_exceeded"
USABLE_STATES = {REFERENCE, OK}
GRID = (6, 8)
LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


@dataclass(frozen=True)
class CameraConfig:
    max_corners: int = 600
    min_features: int = 25
    min_inlier_ratio: float = 0.5
    min_support: float = 0.2            # inliers as a share of the keyframe features expected in view
    min_occupancy: float = 0.5          # share of the frame cells with expected features that also hold inliers
    min_cells: int = 6
    fb_error_px: float = 0.5
    ransac_px: float = 1.5
    max_residual_px: float = 1.0        # RMS misfit of the homography on inlier features
    max_noise_scale: float = 2.5        # cap on scaling the three per-point gates above by the measured tracking noise (motion blur)
    max_hop_sigma_px: float = 1.0       # split-half standard error of one registration, averaged over the frame
    max_uncertainty_px: float = 3.0     # accumulated 1-sigma error along the keyframe chain beyond which frames are unusable
    lk_precision_px: float = 0.02       # floor of the standard error of one registration
    keyframe_overlap: float = 0.7
    keyframe_scale: float = 1.25
    keyframe_min_inliers: int = 100
    keyframe_min_age: int = 5
    new_shot_frames: int = 3            # consecutive mutually consistent frames that confirm a new shot
    max_gap_frames: int = 25
    box_padding: float = 0.10
    border_px: int = 12


def _apply(H, pts):
    p = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(pts))] @ np.asarray(H, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:3]


@dataclass
class CameraMotion:
    offset: np.ndarray            # (T, 2) shift of the image centre against the shot reference, NaN when unknown. Display only.
    state: list
    events: list                  # reason a shot started on this frame, else None
    segment: np.ndarray
    confidence: np.ndarray
    inliers: np.ndarray
    uncertainty_px: np.ndarray
    segments: list = field(default_factory=list)
    matrix: np.ndarray = None     # (T, 3, 3) frame image coordinates to shot reference image coordinates, NaN when unknown
    touchline: EdgeMapping | None = None

    def __post_init__(self):
        if self.matrix is None:   # records written by the earlier translation-only model
            m = np.tile(np.eye(3), (len(self.state), 1, 1))
            m[:, 0, 2], m[:, 1, 2] = -self.offset[:, 0], -self.offset[:, 1]
            self.matrix = m

    @property
    def usable(self):
        return np.array([s in USABLE_STATES for s in self.state]) & np.isfinite(self.matrix).all(axis=(1, 2))

    def to_reference(self, frame, point):
        return self.map_to_reference([frame], [point])[0]

    def map_to_reference(self, frames, points):
        """Vectorised: image points of the given frames in the reference image coordinates of their shots."""
        pts = np.asarray(points, float).reshape(-1, 2)
        if self.touchline is not None:
            pts = self.touchline.undo(np.asarray(frames, int), pts)
        p = np.einsum("nij,nj->ni", self.matrix[np.asarray(frames, int)], np.c_[pts, np.ones(len(pts))])
        with np.errstate(divide="ignore", invalid="ignore"):
            return p[:, :2] / p[:, 2:3]

    def from_reference(self, frame):
        """Projective part only. Use image_pixels after projection for any local touchline adjustment."""
        m = self.matrix[frame]
        return np.linalg.inv(m) if np.isfinite(m).all() and self.state[frame] in USABLE_STATES else None

    def image_pixels(self, frame, pixels):
        return pixels if self.touchline is None else self.touchline.to_image(frame, pixels)

    def state_counts(self):
        return {s: self.state.count(s) for s in sorted(set(self.state))}

    @staticmethod
    def static(n):
        return CameraMotion(np.zeros((n, 2)), [REFERENCE] + [OK] * (n - 1), [None] * n, np.zeros(n, int), np.ones(n), np.full(n, 999),
                            np.zeros(n), [dict(id=0, start=0, end=n - 1, started_by="start", calibration_valid=True)])


def _mask(shape, boxes, pad, border=0):
    m = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes or ():
        px, py = pad * (x2 - x1), pad * (y2 - y1)
        m[max(0, int(y1 - py)):max(0, int(y2 + py)), max(0, int(x1 - px)):max(0, int(x2 + px))] = 0
    if border:
        m[:border], m[-border:], m[:, :border], m[:, -border:] = 0, 0, 0, 0
    return m


def _features(gray, boxes, cfg):
    """Corners are taken per grid cell so a highly textured region, such as a player, cannot outnumber the background."""
    mask, (h, w) = _mask(gray.shape, boxes, cfg.box_padding, cfg.border_px), gray.shape
    rows, cols = GRID
    per_cell = max(1, cfg.max_corners // (rows * cols))
    found = []
    for r in range(rows):
        for c in range(cols):
            y0, y1, x0, x1 = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
            pts = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], per_cell, 0.01, 8, mask=mask[y0:y1, x0:x1], blockSize=7)
            if pts is not None:
                found.append(pts.reshape(-1, 2) + np.float32([x0, y0]))
    return np.concatenate(found).astype(np.float32) if found else np.zeros((0, 2), np.float32)


def _cells(pts, shape):
    h, w = shape
    rows, cols = GRID
    return set((np.clip((pts[:, 1] * rows / h).astype(int), 0, rows - 1) * cols + np.clip((pts[:, 0] * cols / w).astype(int), 0, cols - 1)).tolist())


def _split_half_sigma(a, b, shape):
    """Standard error of the homography fitted to all pairs: half the RMS disagreement of two half-sample fits over the frame."""
    order = np.lexsort((a[:, 1], a[:, 0]))
    back = []
    for half in (order[0::2], order[1::2]):
        if len(half) < 8:
            return np.inf
        H, _ = cv2.findHomography(a[half], b[half], 0)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            return np.inf
        back.append(np.linalg.inv(H))
    h, w = shape
    grid = np.array([[x, y] for x in np.linspace(0.1, 0.9, 5) * w for y in np.linspace(0.1, 0.9, 4) * h])
    d = _apply(back[0], grid) - _apply(back[1], grid)
    return 0.5 * float(np.sqrt((d ** 2).sum(1).mean())) if np.isfinite(d).all() else np.inf


def _view(G, shape):
    """Share of the destination frame that the source frame covers, and the local scale of the mapping at the frame centre."""
    h, w = shape
    try:
        inv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        return 0.0, np.inf
    grid = np.array([[x, y] for x in np.linspace(0.05, 0.95, 8) * w for y in np.linspace(0.05, 0.95, 6) * h])
    q = _apply(inv, grid)
    inside = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    c = np.array([[w / 2, h / 2], [w / 2 + 1, h / 2], [w / 2, h / 2 + 1]])
    p = _apply(G, c)
    area = abs(np.linalg.det(np.array([p[1] - p[0], p[2] - p[0]])))
    return float(inside.mean()), float(np.sqrt(area)) if np.isfinite(area) and area > 0 else np.inf


def _sane(G, shape):
    if G is None or not np.isfinite(G).all():
        return False
    h, w = shape
    p = np.c_[np.float64([[0, 0], [w, 0], [w, h], [0, h]]), np.ones(4)] @ G.T
    if not (np.all(p[:, 2] > 1e-9) or np.all(p[:, 2] < -1e-9)):
        return False
    q = p[:, :2] / p[:, 2:3]
    area = 0.5 * sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
    return 0.25 * w * h < area < 4.0 * w * h


def _register(src_gray, src_pts, gray, boxes, guess, cfg):
    """Homography from the source frame to this frame. guess predicts it; the source is warped by the guess before tracking."""
    shape = gray.shape
    h, w = shape
    out = dict(ok=False, problem=INSUFFICIENT_FEATURES, expected=0, kept=0, inliers=0, ratio=0.0, support=0.0, occupancy=0.0, sigma=np.inf)
    if src_pts is None or len(src_pts) < cfg.min_features:
        return out
    pred = _apply(guess, src_pts).astype(np.float32)
    b = cfg.border_px
    vis = np.isfinite(pred).all(1) & (pred[:, 0] >= b) & (pred[:, 0] < w - b) & (pred[:, 1] >= b) & (pred[:, 1] < h - b)
    mask = _mask(shape, boxes, cfg.box_padding) if len(boxes or ()) else None
    if mask is not None:
        vis[vis] = mask[pred[vis, 1].astype(int), pred[vis, 0].astype(int)] > 0
    out["expected"] = int(vis.sum())
    if out["expected"] < cfg.min_features:
        return out
    warped = src_gray if np.allclose(guess, np.eye(3), atol=1e-12) else cv2.warpPerspective(src_gray, guess, (w, h), flags=cv2.INTER_LINEAR)
    p0 = pred[vis].reshape(-1, 1, 2)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(warped, gray, p0, None, **LK)
    back, s0, _ = cv2.calcOpticalFlowPyrLK(gray, warped, p1, None, **LK)
    fb = np.linalg.norm(back - p0, axis=2).ravel()
    tracked = (s1.ravel() == 1) & (s0.ravel() == 1)
    # Blur spreads every track, not one region, so the per-point gates follow the measured noise. The fit-precision limits stay fixed.
    noise = min(cfg.max_noise_scale, max(1.0, 2.0 * float(np.median(fb[tracked])) / cfg.fb_error_px)) if tracked.any() else 1.0
    out["noise_scale"] = noise
    keep = tracked & (fb < cfg.fb_error_px * noise)
    p1 = p1.reshape(-1, 2)
    keep &= (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
    if mask is not None:
        keep &= mask[np.clip(p1[:, 1].astype(int), 0, h - 1), np.clip(p1[:, 0].astype(int), 0, w - 1)] > 0
    a, c = src_pts[vis][keep].astype(np.float64), p1[keep].astype(np.float64)
    out["kept"] = len(a)
    if len(a) < cfg.min_features:
        return out
    G, inl = cv2.findHomography(a, c, cv2.RANSAC, cfg.ransac_px * noise, maxIters=2000, confidence=0.995)
    if G is None or inl is None or inl.sum() < cfg.min_features:
        out["inliers"] = 0 if inl is None else int(inl.sum())
        return out
    inl = inl.ravel().astype(bool)
    a, c = a[inl], c[inl]
    refit, _ = cv2.findHomography(a, c, 0)
    G = refit if refit is not None else G
    G = G / G[2, 2] if abs(G[2, 2]) > 1e-12 else G
    resid = float(np.sqrt(((_apply(G, a) - c) ** 2).sum(1).mean()))
    expected_cells, inlier_cells = _cells(pred[vis], shape), _cells(c, shape)
    overlap, scale = _view(G, shape)
    out.update(G=G, inliers=int(inl.sum()), ratio=float(inl.mean()), support=float(inl.sum() / out["expected"]),
               occupancy=len(inlier_cells) / max(len(expected_cells), 1), cells=len(inlier_cells), resid_rms=resid, overlap=overlap, scale=scale,
               problem=INCONSISTENT_MOTION)
    if (out["ratio"] < cfg.min_inlier_ratio or out["support"] < cfg.min_support or out["occupancy"] < cfg.min_occupancy
            or out["cells"] < cfg.min_cells or resid > cfg.max_residual_px * noise or not _sane(G, shape)):
        return out
    out["sigma"] = max(_split_half_sigma(a, c, shape), cfg.lk_precision_px)
    if out["sigma"] > cfg.max_hop_sigma_px:
        return out
    out.update(ok=True, problem=None)
    return out


def _motion_generator(config):
    """Push-driven: send (frame, boxes) pairs and receive the latest per-frame record; send None to finish."""
    cfg = config
    matrices, offsets, states, events, segs, conf, inl_n, unc = [], [], [], [], [], [], [], []
    segments = []
    key = None              # keyframe: gray, pts, M (keyframe to reference), var, index
    guess = np.eye(3)       # keyframe to the last registered frame
    prev = None             # previous frame: gray, boxes, pts (found on demand), and M, var when it was registered
    last, drift = None, None  # last registered frame, and the frame-to-frame motion since it (a prediction only, never a result)
    velocity = None         # the latest measured motion between consecutive frames, used to bridge a step that could not be measured
    gap = streak = 0
    centre = None

    def emit(M, state, event, sigma, confidence, inliers, seg_id):
        matrices.append(np.full((3, 3), np.nan) if M is None else M)
        offsets.append([np.nan, np.nan] if M is None else (centre - _apply(M, centre[None])[0]).tolist())
        states.append(state); events.append(event); conf.append(confidence); inl_n.append(inliers); unc.append(sigma); segs.append(seg_id)

    def fail(state, seg_id, n=0):
        emit(None, state, None, np.nan, 0.0, n, seg_id)

    def start(t, gray, pts, event):
        nonlocal key, guess, gap, streak
        if segments:
            segments[-1]["end"] = t - 1
        segments.append(dict(id=len(segments), start=t, end=None, started_by=event, calibration_valid=not segments))
        key = dict(gray=gray, pts=pts, M=np.eye(3), var=0.0, index=t)
        guess, gap, streak = np.eye(3), 0, 0
        emit(np.eye(3), REFERENCE, event, 0.0, 1.0, 0, segments[-1]["id"])

    def points(f):
        if f["pts"] is None:
            f["pts"] = _features(f["gray"], f["boxes"], cfg)
        return f["pts"]

    def pair(a, f):
        return _register(a["gray"], points(a), f["gray"], f["boxes"], np.eye(3), cfg) if a is not None else dict(ok=False)

    def moving(G):
        return G is not None and np.abs(_apply(G, centre[None]) - centre).max() > 0.5   # duplicated frames carry no motion to extrapolate

    t = -1
    while True:
        item = yield (None if not states else dict(offset=offsets[-1], state=states[-1], event=events[-1], segment=segs[-1], confidence=conf[-1],
                                                   inliers=inl_n[-1], uncertainty=unc[-1], keyframe=None if key is None else key["index"],
                                                   h=None if not np.isfinite(matrices[-1]).all() else matrices[-1].ravel().tolist()))
        if item is None:
            break
        frame, boxes = item
        t += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if centre is None:
            centre = np.array([gray.shape[1] / 2, gray.shape[0] / 2])
        cur = dict(gray=gray, boxes=boxes, pts=None, M=None, var=None)
        seg_id = segments[-1]["id"] if segments else -1

        if key is None:
            # A shot starts on a frame with enough background that agrees with the frame before it, so a wipe or a fade starts nothing.
            ready = len(points(cur)) >= cfg.min_features and (not segments or pair(prev, cur)["ok"])
            if ready:
                start(t, gray, cur["pts"], "start" if not segments else LOST_TRACKING)
                cur.update(M=np.eye(3), var=0.0)
                last, drift = cur, np.eye(3)
            else:
                fail(LOST_TRACKING if segments else INSUFFICIENT_FEATURES, seg_id)
            prev = cur
            continue

        reg, source = _register(key["gray"], key["pts"], gray, boxes, guess, cfg), key
        chained = False
        if not reg["ok"] and prev is not None and prev["M"] is not None and key["index"] != t - 1:
            # The keyframe no longer matches (blur, a fast pan) but the previous frame may: continue the chain from it.
            alt = pair(prev, cur)
            if alt["ok"] and len(points(cur)) >= cfg.min_features:
                reg, source, chained = alt, prev, True
        if reg["ok"]:
            M = source["M"] @ np.linalg.inv(reg["G"])
            M = M / M[2, 2]
            var = source["var"] + reg["sigma"] ** 2
            sigma = float(np.sqrt(var))
            gap, streak = 0, 0
            if sigma > cfg.max_uncertainty_px:
                if np.sqrt(source["var"]) > cfg.max_uncertainty_px and len(points(cur)) >= cfg.min_features:
                    start(t, gray, cur["pts"], UNCERTAINTY_EXCEEDED)   # the chain itself is exhausted: later frames cannot recover
                    cur.update(M=np.eye(3), var=0.0)
                    last, drift = cur, np.eye(3)
                else:
                    fail(UNCERTAINTY_EXCEEDED, seg_id, reg["inliers"])
                    drift = None
                    if not chained:
                        guess = reg["G"]
                prev = cur
                continue
            emit(M, OK, None, sigma, float(max(0.0, min(1.0, reg["inliers"] / 100, reg["ratio"], 1 - sigma / cfg.max_uncertainty_px))),
                 reg["inliers"], seg_id)
            cur.update(M=M, var=var)
            if prev is not None and prev["M"] is not None and moving(np.linalg.inv(M) @ prev["M"]):
                velocity = np.linalg.inv(M) @ prev["M"]
            last, drift = cur, np.eye(3)
            aged = reg["inliers"] < cfg.keyframe_min_inliers and t - key["index"] >= cfg.keyframe_min_age
            moved = reg["overlap"] < cfg.keyframe_overlap or not (1 / cfg.keyframe_scale < reg["scale"] < cfg.keyframe_scale)
            if chained or ((aged or moved) and len(points(cur)) >= cfg.min_features):
                key, guess = dict(gray=gray, pts=cur["pts"], M=M, var=var, index=t), np.eye(3)
            else:
                guess = reg["G"]
            prev = cur
            continue

        gap += 1
        step = pair(prev, cur)
        streak = streak + 1 if step["ok"] else 0
        if step["ok"] and moving(step["G"]):
            velocity = step["G"]
        motion = step["G"] if step["ok"] else velocity
        drift = motion @ drift if motion is not None and drift is not None else None
        # Before calling this a new shot, register the frame directly against the last registered one, with the frame-to-frame motion
        # as the starting guess. The result must pass the same tests as any registration, so a real cut still starts a new shot.
        back = _register(last["gray"], points(last), gray, boxes, drift, cfg) if drift is not None and last is not None else dict(ok=False)
        if back["ok"] and len(points(cur)) >= cfg.min_features:
            M = last["M"] @ np.linalg.inv(back["G"])
            M = M / M[2, 2]
            var = last["var"] + back["sigma"] ** 2
            sigma = float(np.sqrt(var))
            if sigma <= cfg.max_uncertainty_px:
                emit(M, OK, None, sigma, float(max(0.0, min(1.0, back["inliers"] / 100, back["ratio"], 1 - sigma / cfg.max_uncertainty_px))),
                     back["inliers"], seg_id)
                cur.update(M=M, var=var)
                key, guess, last, drift, gap, streak = dict(gray=gray, pts=cur["pts"], M=M, var=var, index=t), np.eye(3), cur, np.eye(3), 0, 0
                prev = cur
                continue
        if streak >= cfg.new_shot_frames and len(points(cur)) >= cfg.min_features:
            # Abrupt: every frame since the last registered one belongs to the run that confirms the new view.
            start(t, gray, cur["pts"], CAMERA_CUT if gap <= cfg.new_shot_frames + 1 else LOST_TRACKING)
            cur.update(M=np.eye(3), var=0.0)
            last, drift = cur, np.eye(3)
        elif gap > cfg.max_gap_frames:
            key = None
            fail(LOST_TRACKING, seg_id, reg["inliers"])
        else:
            fail(reg["problem"], seg_id, reg["inliers"])
        prev = cur
    if segments:
        segments[-1]["end"] = len(states) - 1
    return CameraMotion(np.array(offsets, float).reshape(-1, 2), states, events, np.array(segs, int), np.array(conf), np.array(inl_n),
                        np.array(unc, float), segments, np.array(matrices, float).reshape(-1, 3, 3))


class CameraTracker:
    """Frame-by-frame camera registration with bounded state: the keyframe, the previous frame and per-frame scalars are kept."""

    def __init__(self, config=CameraConfig()):
        self._generator = _motion_generator(config)
        next(self._generator)

    def update(self, frame, boxes=None):
        """Returns the record of this frame: offset, state, event, segment, confidence, inliers, uncertainty, keyframe, h."""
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
