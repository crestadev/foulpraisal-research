"""Local far-touchline alignment on top of the saved pitch projection.

The image and player boxes never move. A small vertical displacement measured
on the paint fades to zero at the projection of a parallel line 12 m infield.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .camera import _apply
from .geometry import _grass

METHOD = "far_touchline_v1"
BAND_M = 12.
MAX_SHIFT = 5.
GRID = np.linspace(-1., 1., 21)


def section(projection, pitch, width):
    """Return visible x limits, line heights at those limits and taper widths in pixels."""
    length, span = pitch.length, pitch.width
    corners = np.array([[0., 0.], [length, 0.], [0., span], [length, span]])
    depth = corners @ projection[2, :2] + projection[2, 2]
    if span < 2*BAND_M or not (np.all(depth > 1e-8) or np.all(depth < -1e-8)):
        return None
    ends = _apply(projection, corners).reshape(2, 2, 2)
    far = int(ends[0, :, 1].mean() > ends[1, :, 1].mean())
    a, b = ends[far]
    left, right = max(2., min(a[0], b[0])), min(width-3., max(a[0], b[0]))
    if right-left < max(.35*width, 400) or abs(a[1]-b[1]) > .3*abs(a[0]-b[0]):
        return None
    y = span-BAND_M if far else BAND_M
    c, d = _apply(projection, [[0., y], [length, y]])
    if abs(c[0]-d[0]) < 1:
        return None

    def heights(p, q):
        return p[1] + (np.array([left, right])-p[0])*(q[1]-p[1])/(q[0]-p[0])

    top = heights(a, b)
    band = heights(c, d)-top
    if min(band) < 5*MAX_SHIFT:
        return None
    return np.r_[left, right, top, band]


def _observations(image, bounds, boxes):
    """Measure narrow white ridges on turf, excluding people and advertising."""
    left, right, y0, y1 = bounds[:4]
    x = np.arange(np.ceil(left)+8, int(right)-8)
    y = y0 + (y1-y0)*(x-left)/(right-left)
    keep = (y > 13) & (y < image.shape[0]-14)
    for x1, top, x2, bottom in boxes:
        keep &= (x < x1-6) | (x > x2+6) | (y < top-12) | (y > bottom+12)
    x, y = x[keep], y[keep]
    if len(x) < 300:
        return None
    offsets = np.arange(-12, 13)
    grid = np.stack(np.broadcast_arrays(x[:, None], y[:, None]+offsets), axis=-1)
    strip = cv2.remap(image, grid.astype(np.float32), None, cv2.INTER_LINEAR)
    u = (x-left)/(right-left)*2-1
    group = ((u+1)*15).astype(int)
    points = []
    for i in np.unique(group):
        mask = group == i
        if mask.sum() < 12:
            continue
        # The median suppresses perpendicular lines and isolated bright pixels.
        color = np.median(strip[mask], axis=0)
        bright = color.min(axis=1)
        peak = bright[3:-3] - np.maximum(bright[:-6], bright[6:])
        k = peak[4:-4].argmax()+7
        if peak[k-3] < 9 or bright[k]-bright[k+3] < 12 or not _grass(color[[k-3, k+3, k+6]]).all():
            continue
        idx = np.arange(k-2, k+3)
        floor = max(min(bright[k-3:k]), min(bright[k+1:k+4]))
        weights = np.maximum(0, bright[idx]-floor)
        if weights.sum() >= 18:
            points.append((i, np.median(u[mask]), np.average(offsets[idx], weights=weights)))
    return np.array(points).reshape(-1, 3)


def _score(test, coef):
    residual = abs(test[:, 2] - np.polynomial.polynomial.polyval(test[:, 1], coef))
    before = np.minimum(abs(test[:, 2]), 3).mean()
    after = np.minimum(residual, 3).mean()
    if after+.15 >= before or np.median(residual) > .8:
        return None
    return dict(samples=len(test), before_px=float(before), after_px=float(after))


def _estimate(samples):
    if samples is None:
        return None
    # Leave one strip in three out of the spatial fit for a separate agreement check.
    held = samples[:, 0] % 3 == 1
    train, test = samples[~held], samples[held]
    if len(train) < 10 or len(test) < 4 or np.ptp(train[:, 1]) < 1.25 or np.ptp(test[:, 1]) < .85:
        return None
    u, target = train[:, 1], train[:, 2]
    design = np.column_stack((np.ones_like(u), u, u*u))
    coef = np.zeros(3)
    for _ in range(6):
        error = target - design @ coef
        weighted = design / (1 + (error[:, None]/1.1)**2)
        coef = np.linalg.solve(weighted.T @ design + np.diag([.005, .01, .05]), weighted.T @ target)
    good = abs(design @ coef-target) < .85
    if good.sum() < .7*len(train) or np.ptp(u[good]) < 1.2:
        return None
    if abs(np.polynomial.polynomial.polyval(GRID, coef)).max() > MAX_SHIFT or not _score(test, coef):
        return None
    return coef, test


class EdgeMapping:
    """Invertible correction in image coordinates, indexed by frame."""

    def __init__(self, params):
        self.params = params

    @staticmethod
    def _shift(params, points, inverse):
        left, right, y0, y1, w0, w1, a, b, c = params.T
        x, y = points.T
        t = (x-left)/(right-left)
        u = np.clip(2*t-1, -1, 1)
        line = y0 + t*(y1-y0)
        band = np.maximum(5*MAX_SHIFT, w0 + t*(w1-w0))
        # Taper horizontally just beyond a visible corner too.
        support = np.clip(1-10*np.maximum(-t, t-1), 0, 1)
        delta = np.clip(a+u*(b+u*c), -MAX_SHIFT, MAX_SHIFT)*support

        def offset(height):
            d = np.minimum(abs(height-line)/band, 1.)
            return delta*(1-d)**2*(1+2*d)

        corrected = points.copy()
        if inverse:
            # The maximum slope is 1.5 * MAX_SHIFT / min(band) <= 0.3.
            for _ in range(10):
                corrected[:, 1] = y - offset(corrected[:, 1])
        else:
            corrected[:, 1] = y + offset(y)
        return corrected

    def to_image(self, frame, pixels):
        params = self.params[frame]
        if not np.isfinite(params[0]):
            return pixels
        return self._shift(params, np.asarray(pixels, float), False)

    def undo(self, frames, pixels):
        params = self.params[frames]
        use = np.isfinite(params[:, 0])
        result = pixels.copy()
        if use.any():
            result[use] = self._shift(params[use], pixels[use], True)
        return result


def _smooth(anchors, bounds, times, limit):
    """Return only stretches bracketed by good checks without a timed gap."""
    params, checks = {}, {}
    if len(anchors) < 3:
        return params, checks
    ids = list(anchors)
    knots = times[ids]
    estimates = np.stack([anchors[f][0] for f in ids])
    groups = []
    for i, f in enumerate(ids):
        lo, hi = np.searchsorted(knots, [knots[i]-.62, knots[i]+.62])
        weights = np.maximum(0, 1-abs(knots[lo:hi]-times[f])/.62)**1.5
        coef = np.average(estimates[lo:hi], axis=0, weights=weights)
        if not _score(anchors[f][1], coef):
            continue
        split = not groups
        if groups:
            j, prev, last = groups[-1][-1]
            change = abs(np.polynomial.polynomial.polyval(GRID, coef-last)).max()
            split = i != j+1 or change > 8*(times[f]-times[prev])
        if split:
            groups.append([])
        groups[-1].append((i, f, coef))
    for group in groups:
        if len(group) < 3:
            continue
        first, last = group[0][1], group[-1][1]
        for (_, a, left), (_, b, right) in zip(group, group[1:]):
            for f in range(a, b+1):
                alpha = (times[f]-times[a])/(times[b]-times[a])
                fade = min(1., (times[f]-times[first])/.6 if first != limit[0] else 1.,
                           (times[last]-times[f])/.6 if last != limit[1] else 1.)
                if fade > 0:
                    coef = fade*((1-alpha)*left + alpha*right)
                    params[str(f)] = np.r_[bounds[f], coef].tolist()
        for _, f, _ in group:
            if str(f) in params:
                score = _score(anchors[f][1], params[str(f)][-3:])
                if score:
                    checks[str(f)] = score
    return params, checks


def measure(video, raw_dir, payloads, times, control):
    """Use the frames checked by pan correction. Keep all original evidence unchanged."""
    from . import pan, run

    raw = run.load_raw(raw_dir)
    times = np.asarray(times, float)
    if len(times) != raw.n or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Touchline refinement needs the saved frame timestamps.")
    if not raw.pan_evidence or "touchline" in raw.pan_evidence:
        raise ValueError("Choose a camera drift analysis without touchline refinement.")
    fits, _ = run.build_calibrations(payloads, raw.camera)
    motion, summary = pan.for_pitch(raw.camera, raw.pan_evidence, fits)
    schedule = {}
    bounds = {}
    for key, shot in raw.pan_evidence["shots"].items():
        if key in summary["skipped_shots"]:
            continue
        fit = fits[int(key)]
        for f in map(int, shot["warps"]):
            limits = section(motion.from_reference(f) @ fit.H_inv, fit.pitch, raw.width)
            if limits is not None:
                bounds[f] = limits
        for f in map(int, shot["checks"]):
            if f in bounds:
                schedule[f] = key
    shots, anchors = {}, {}
    limits = {str(s["id"]): (s["start"], s["end"]) for s in motion.segments}

    def finish():
        if not anchors:
            return
        key = schedule[next(iter(anchors))]
        params, checks = _smooth(anchors, bounds, times, limits[key])
        anchors.clear()
        if params and checks:
            result = shots.setdefault(key, dict(params={}, checks={}))
            result["params"].update(params)
            result["checks"].update(checks)

    if schedule:
        cap = cv2.VideoCapture(str(video))
        try:
            with (raw_dir / "frames.jsonl").open(encoding="utf-8") as stream:
                for f, line in enumerate(stream):
                    control.check()
                    if not cap.grab():
                        raise ValueError("The recording ended before the saved observations.")
                    control.report("analytics", f+1, raw.n+1)
                    if f not in bounds:
                        finish()
                    if f not in schedule:
                        continue
                    if anchors:
                        prev = next(reversed(anchors))
                        if schedule[f] != schedule[prev] or times[f]-times[prev] > pan.MAX_GAP_S:
                            finish()
                    ok, image = cap.retrieve()
                    row = json.loads(line)
                    if not ok or image.shape[:2] != (raw.height, raw.width) or row["frame"] != f:
                        raise ValueError("The recording and touchline observations are not aligned.")
                    boxes = [t["xyxy"] for t in row["tracks"]]
                    boxes.extend(d["xyxy"] for d in row["detections"] if (d["conf"] or 0) >= .25)
                    candidate = _estimate(_observations(image, bounds[f], boxes))
                    if candidate is None:
                        finish()
                    else:
                        anchors[f] = candidate
                if cap.grab():
                    raise ValueError("The recording continues after the saved observations.")
            finish()
        finally:
            cap.release()
    return dict(method=METHOD, sampled_frames=len(schedule), band_m=BAND_M, shots=shots)


def restore(motion, pan_evidence, skipped):
    evidence = pan_evidence["touchline"]
    if evidence["method"] != METHOD:
        raise ValueError("Unknown touchline correction method.")
    params = np.full((len(motion.state), 9), np.nan)
    checks = []
    for key, shot in evidence["shots"].items():
        if key in skipped:
            continue
        allowed = pan_evidence["shots"][key]["warps"]
        if not shot["params"].keys() <= allowed.keys():
            raise ValueError("Touchline correction outside a supported camera interval.")
        ids = np.array(list(shot["params"]), int)
        values = np.array(list(shot["params"].values()), float)
        if (values.shape != (len(ids), 9) or not np.isfinite(values).all()
                or np.any(values[:, 1] <= values[:, 0]) or np.any(values[:, 4:6] < 5*MAX_SHIFT)):
            raise ValueError("Invalid touchline correction parameters.")
        params[ids] = values
        checks.extend(shot["checks"].values())
    summary = dict(method=METHOD, band_m=BAND_M, sampled_frames=evidence["sampled_frames"],
                   corrected_frames=int(np.isfinite(params[:, 0]).sum()), anchors=len(checks))
    for field in ("before_px", "after_px"):
        summary[field] = float(np.mean([check[field] for check in checks])) if checks else None
    return EdgeMapping(params), summary
