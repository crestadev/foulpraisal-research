"""Optional drift correction for the pitch plane. Never move detections or modify the tracker."""
from __future__ import annotations

from dataclasses import replace
import json

import cv2
import numpy as np

from . import calibration as cal, camera, geometry, touchline

METHOD = "pitch_pan_v1"
INTERVAL_S = .24
MAX_GAP_S = .36
MAX_SHIFT_PX = 12.


def _observations(image, projection, lines, boxes):
    """Each stripe constrains only the component perpendicular to the paint."""
    h, w = image.shape[:2]
    mask = camera._mask((h, w), boxes, .14, 16)
    parts = []
    for i, line in enumerate(lines):
        points = camera._apply(projection, line)
        tangent = np.gradient(points, axis=0)
        scale = np.linalg.norm(tangent, axis=1)
        x, y = points.T
        keep = ((x >= 16) & (x < w-16) & (y >= 16) & (y < h-16)
                & (scale > .2) & (scale < 40))
        if keep.sum() < 3:
            continue
        normals = tangent[keep, ::-1] * [-1., 1.] / scale[keep, None]
        parts.append(np.column_stack([points[keep], normals, np.full(keep.sum(), i)]))
    if not parts:
        return None
    samples = np.vstack(parts)
    samples = samples[mask[samples[:, 1].astype(int), samples[:, 0].astype(int)] > 0]
    if len(samples) < 90:
        return None
    offset, good = geometry._stripe_offsets(image, samples[:, :2], samples[:, 2:4], radius=10)
    return np.column_stack([samples[good], offset[good]])


def _supported(samples, shape, minimum):
    h, w = shape
    if len(samples) < minimum or len(np.unique(samples[:, 4])) < 3:
        return False
    normals = samples[:, 2:4]
    return (np.ptp(samples[:, 0]) > .4*w and np.ptp(samples[:, 1]) > .25*h
            and np.linalg.eigvalsh(normals.T @ normals / len(samples))[0] > .08)


def _ground_penalty(projection, pitch, shape):
    """Penalise physical displacement across visible turf, especially near the far touchline."""
    h, w = shape
    ground = np.array([(x, y) for x in np.linspace(0, pitch.length, 15)
                       for y in np.linspace(0, pitch.width, 10)])
    pixels = camera._apply(projection, ground)
    inside = ((pixels[:, 0] > 0) & (pixels[:, 0] < w) & (pixels[:, 1] > 0) & (pixels[:, 1] < h))
    if inside.sum() < 6:
        return None
    pixels = pixels[inside]
    # Jacobian of the inverse projection converts a local pixel displacement to metres.
    inv = np.linalg.inv(projection)
    depth = pixels @ inv[2, :2] + inv[2, 2]
    if np.any(abs(depth) < 1e-10):
        return None
    jac = (inv[:2, :2] - ground[inside, :, None]*inv[2, :2]) / depth[:, None, None]
    x, y = ((pixels - [w/2, h/2]) / (w/2)).T
    one, zero = np.ones_like(x), np.zeros_like(x)
    dx = np.column_stack([one, zero, x, y, zero, zero, -x*x, -x*y])
    dy = np.column_stack([zero, one, zero, zero, x, y, -x*y, -y*y])
    field = (jac @ np.stack([dx, dy], axis=1)).reshape(-1, 8)
    # A 25 cm correction costs as much as a one-pixel residual in the average loss.
    return field.T @ field / (len(pixels) * .25**2)


def _fit(samples, shape, penalty):
    """Small homography about the image centre. Regularise weak directions toward no change."""
    h, w = shape
    centre, scale = np.array([w/2, h/2]), w/2
    x, y = ((samples[:, :2] - centre) / scale).T
    u, v = samples[:, 2:4].T
    target = samples[:, 5]
    radial = u*x + v*y
    # First-order normal displacement for translation, affine and perspective terms.
    design = np.column_stack([u, v, u*x, u*y, v*x, v*y, -radial*x, -radial*y])
    beta = np.zeros(8)
    prior = (np.eye(8)*.004 + penalty)*len(target)
    for _ in range(6):
        error = design @ beta - target
        weight = 1 / (1 + (error / 1.65)**2)
        weighted = weight[:, None] * design
        beta = np.linalg.solve(weighted.T @ design + prior, weighted.T @ target)
    tx, ty, xx, xy, yx, yy, px, py = beta
    local = np.eye(3) + np.array([[xx, xy, tx], [yx, yy, ty], [px, py, 0.]]) / scale
    pixels = np.array([[scale, 0, centre[0]], [0, scale, centre[1]], [0, 0, 1.]])
    warp = pixels @ local @ np.linalg.inv(pixels)
    return warp / warp[2, 2]


def _corners(warp, shape):
    h, w = shape
    return camera._apply(warp, [[0, 0], [w, 0], [w, h], [0, h]])


def _bounded(warp, shape):
    return (camera._sane(warp, shape)
            and np.max(np.linalg.norm(_corners(warp, shape) - _corners(np.eye(3), shape), axis=1)) <= MAX_SHIFT_PX)


def _check(warp, test):
    shift = camera._apply(warp, test[:, :2]) - test[:, :2]
    residual = (shift * test[:, 2:4]).sum(axis=1) - test[:, 5]
    # Clip gross mismatches so removing a few outliers cannot win the comparison.
    return [float(np.minimum(abs(v), 3).mean()) for v in (test[:, 5], residual)]


def _candidate(image, projection, pitch, lines, boxes):
    samples = _observations(image, projection, lines, boxes)
    if samples is None:
        return None
    # Reserve whole spatial cells. Adjacent pixels from a single stripe are correlated.
    held = (np.floor(samples[:, 0]/45) + np.floor(samples[:, 1]/45)) % 3 == 1
    train, test = samples[~held], samples[held]
    shape = image.shape[:2]
    if not _supported(train, shape, 60) or not _supported(test, shape, 30):
        return None
    penalty = _ground_penalty(projection, pitch, shape)
    if penalty is None:
        return None
    warp = _fit(train, shape, penalty)
    if not _bounded(warp, shape):
        return None
    before, after = _check(warp, test)
    return (warp, test) if after + .08 < before else None


def _smooth(anchors, times, shape, start, end):
    """Interpolate low-frequency residuals only inside supported spans of one usable shot."""
    warps, checks = {}, {}
    if len(anchors) < 3:
        return warps, checks
    frames = np.array(list(anchors))
    knots = times[frames]
    matrices = np.stack([anchors[f][0] for f in frames])
    valid = []
    for i, f in enumerate(frames):
        lo, hi = np.searchsorted(knots, [knots[i]-.72, knots[i]+.72])
        weights = np.maximum(0., 1 - abs(knots[lo:hi]-knots[i])/.72)**1.5
        warp = np.average(matrices[lo:hi], axis=0, weights=weights)
        test = anchors[f][1]
        before, after = _check(warp, test)
        if not _bounded(warp, shape) or after + .04 >= before:
            continue
        valid.append((i, int(f), warp))
    # Break at failed checks or abrupt changes. Fade back to the original inside each span.
    groups = []
    for i, f, warp in valid:
        split = not groups
        if groups:
            j, prev, last = groups[-1][-1]
            change = np.max(np.linalg.norm(_corners(warp, shape) - _corners(last, shape), axis=1))
            split = i != j+1 or change > 16*(times[f]-times[prev])
        if split:
            groups.append([])
        groups[-1].append((i, f, warp))
    for group in groups:
        if len(group) < 3:
            continue
        first, last = group[0][1], group[-1][1]
        for (_, a, left), (_, b, right) in zip(group, group[1:]):
            for f in range(a, b+1):
                alpha = (times[f]-times[a])/(times[b]-times[a])
                fade = min(1., (times[f]-times[first])/.6 if first != start else 1.,
                           (times[last]-times[f])/.6 if last != end else 1.)
                if fade > 0:
                    warp = (1-alpha)*left + alpha*right
                    warps[f] = np.eye(3) + fade*(warp-np.eye(3))
        for _, f, _ in group:
            if f in warps:
                before, after = _check(warps[f], anchors[f][1])
                checks[f] = dict(samples=len(anchors[f][1]), before_px=before, after_px=after)
    return warps, checks


def _plan(motion, fits, times):
    """Schedule regular checks within continuous camera runs, including the ends."""
    schedule = {}
    usable = motion.usable
    for shot in motion.segments:
        key = shot["id"]
        fit = fits.get(key)
        if fit is None or fit.inliers.sum() < 6 or cal.assess(fit)["consistency_grade"] != "consistent":
            continue
        lines = cal.pitch_markings(fit.pitch, step=.28)
        ids = np.arange(shot["start"], shot["end"]+1)
        ids = ids[usable[ids] & (motion.segment[ids] == key)]
        gaps = (np.diff(ids) > 1) | (np.diff(times[ids]) > MAX_GAP_S)
        for run in np.split(ids, np.flatnonzero(gaps)+1):
            if len(run) < 3:
                continue
            start, end = int(run[0]), int(run[-1])
            step = max(1, round(INTERVAL_S/np.median(np.diff(times[run]))))
            for f in range(start, end+1, step):
                schedule[f] = (key, start, end, lines)
            schedule[end] = (key, start, end, lines)
    return schedule


def measure(video, raw_dir, payloads, times, control):
    """Read only the authorised source and saved observations. Never cross a camera gap."""
    from . import run

    raw = run.load_raw(raw_dir)
    fits, _ = run.build_calibrations(payloads, raw.camera)
    times = np.asarray(times, float)
    if len(times) != raw.n or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Pan correction needs the original increasing frame timestamps.")
    plan = _plan(raw.camera, fits, times)
    shots = {}
    anchors = {}
    shape = (raw.height, raw.width)

    def finish():
        if not anchors:
            return
        shot, start, end, _ = plan[next(iter(anchors))]
        warps, checks = _smooth(anchors, times, shape, start, end)
        anchors.clear()
        if warps:
            fit = fits[shot]
            entry = shots.setdefault(str(shot), dict(base_h=fit.H.tolist(), pitch=[fit.pitch.length, fit.pitch.width],
                                                     checks={}, warps={}))
            entry["warps"].update({str(f): m.tolist() for f, m in warps.items()})
            entry["checks"].update({str(f): v for f, v in checks.items()})

    if plan:
        cap = cv2.VideoCapture(str(video))
        try:
            with (raw_dir / "frames.jsonl").open(encoding="utf-8") as stream:
                for f, line in enumerate(stream):
                    control.check()
                    if not cap.grab():
                        raise ValueError("The recording ended before the saved observations.")
                    control.report("analytics", f+1, raw.n+1)
                    if f not in plan:
                        continue
                    shot, start, end, lines = plan[f]
                    if anchors and (f == start or times[f] - times[next(reversed(anchors))] > MAX_GAP_S):
                        finish()
                    ok, image = cap.retrieve()
                    row = json.loads(line)
                    if not ok or image.shape[:2] != shape or row["frame"] != f:
                        raise ValueError("The recording and camera observations are not aligned.")
                    boxes = [d["xyxy"] for d in row["detections"] if (d["conf"] or 0) >= .25]
                    boxes.extend(t["xyxy"] for t in row["tracks"])
                    projection = raw.camera.from_reference(f) @ fits[shot].H_inv
                    candidate = _candidate(image, projection, fits[shot].pitch, lines, boxes)
                    if candidate is None:
                        finish()
                    else:
                        anchors[f] = candidate
                if cap.grab():
                    raise ValueError("The recording continues after the saved observations.")
            finish()
        finally:
            cap.release()
    return dict(method=METHOD, sampled_frames=len(plan), shots=shots)


def for_pitch(motion, evidence, fits):
    """Only pitch projections use the correction. Fit landmarks and track boxes in original pixels."""
    if not evidence:
        return motion, None
    if evidence["method"] != METHOD:
        raise ValueError("Unknown camera correction method.")
    matrix = motion.matrix.copy()
    usable = motion.usable
    checks, skipped = [], []
    count = 0
    for key, shot in evidence["shots"].items():
        fit = fits.get(int(key))
        if (fit is None or [fit.pitch.length, fit.pitch.width] != shot["pitch"]
                or not np.allclose(fit.H, shot["base_h"], rtol=1e-9, atol=1e-10)):
            skipped.append(key)
            continue
        frames = np.array(list(shot["warps"]), dtype=int)
        if (np.any(frames < 0) or np.any(frames >= len(usable)) or not usable[frames].all()
                or np.any(motion.segment[frames] != int(key))):
            raise ValueError("The corrections do not match the saved shot.")
        # A maps the projected stripes to the paint. For measured feet the inverse acts first.
        warps = np.array(list(shot["warps"].values()), float)
        matrix[frames] = matrix[frames] @ np.linalg.inv(warps)
        count += len(frames)
        checks.extend(shot["checks"].values())
    summary = dict(method=METHOD, sampled_frames=evidence["sampled_frames"], corrected_frames=count,
                   anchors=len(checks), skipped_shots=skipped)
    for stage in ("before_px", "after_px"):
        summary[stage] = float(np.mean([v[stage] for v in checks])) if checks else None
    edge = None
    if "touchline" in evidence:
        edge, summary["touchline"] = touchline.restore(motion, evidence, skipped)
    return replace(motion, matrix=matrix, touchline=edge), summary
