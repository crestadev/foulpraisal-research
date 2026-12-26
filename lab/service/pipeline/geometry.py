"""Optional geometry checks on an authorised recording. No model calls or changes to tracking."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json

import cv2
import numpy as np

from . import calibration as cal
from .camera import _apply

METHOD = "paint_and_boot_v1"


def _grass(bgr):
    b, g, r = bgr.T
    return (g > b + 8) & (g > r + 6)


def _stripe_offsets(image, pixels, normals, radius=12):
    """Search across the line for a narrow bright ridge with green turf on both sides."""
    search = np.arange(-radius-6, radius+7, dtype=np.float32)
    points = pixels[:, None] + normals[:, None] * search[None, :, None]
    samples = cv2.remap(image, points.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    brightness = samples.min(axis=2)
    score = brightness[:, 6:-6] - np.maximum(brightness[:, :-12], brightness[:, 12:])
    rows = np.arange(len(pixels))
    peak = np.argmax(score, axis=1) + 6
    a, b = samples[rows, peak-6], samples[rows, peak+6]
    valid = _grass(a) & _grass(b) & (score.max(axis=1) > 22)
    # Intensity-weighted subpixel centre, including anti-aliased stripe edges.
    offsets = np.arange(-4, 5)
    floor = np.maximum(a.min(axis=1), b.min(axis=1))
    weights = np.maximum(brightness[rows[:, None], peak[:, None]+offsets] - floor[:, None], 0)
    centre = search[peak] + (weights @ offsets) / np.maximum(1, weights.sum(axis=1))
    return centre, valid


def refine_intersection(image, pitch_to_frame, landmark, click, lines):
    """Correct a nearby intersection only when two independent stripe directions agree."""
    predicted = _apply(pitch_to_frame, [landmark])[0]
    observations = []
    for line in lines:
        if np.min(np.linalg.norm(line-landmark, axis=1)) > .12:
            continue
        projected = _apply(pitch_to_frame, line)
        distance = np.linalg.norm(projected-predicted, axis=1)
        # Ignore the intersection itself. Sample both arms away from the crossing.
        keep = (distance >= 12) & (distance < 65)
        if keep.sum() < 6:
            continue
        normals = np.gradient(projected, axis=0)[keep, ::-1] * [-1., 1.]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
        offsets, valid = _stripe_offsets(image, projected[keep], normals)
        if valid.sum() < 6:
            continue
        consistent = valid & (abs(offsets - np.median(offsets[valid])) < 1.65)
        if consistent.sum() < max(6, .42 * len(valid)):
            continue
        observations.append((normals[consistent], offsets[consistent]))
    if len(observations) < 2:
        return None
    directions = np.vstack([n for n, _ in observations])
    targets = np.concatenate([d for _, d in observations])
    shift, _, rank, values = np.linalg.lstsq(directions, targets, rcond=None)
    if rank != 2 or values.min() < values.max()*.16 or np.median(abs(directions @ shift-targets)) > 1:
        return None
    point = predicted + shift
    if np.linalg.norm(point-click) > 12 or not (0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0]):
        return None
    return point.round(2).tolist()


def _accept_fit(before, after):
    """Never discard existing inliers or expand a small local correction into a large warp."""
    if after is None or before.inliers.sum() < 6 or np.any(before.inliers & ~after.inliers):
        return False
    old, new = cal.assess(before), cal.assess(after)
    # Comparing different subsets could reward a fit that failed on the hardest point.
    for assessment in (old, new):
        loo = assessment.get("leave_one_out_m")
        if not loo or loo["failed_folds"] or "median" not in loo:
            return False
    anchors = before.image_points[before.inliers]
    delta = _apply(after.H, anchors) - _apply(before.H, anchors)
    return (new["consistency_grade"] == "consistent"
            and new["leave_one_out_m"]["median"] <= old["leave_one_out_m"]["median"]
            and new["fitted_residuals"]["pitch_m"]["mean"] < old["fitted_residuals"]["pitch_m"]["mean"]
            and np.linalg.norm(delta, axis=1).max() < 1.)


def alignment_plan(payloads, camera, calibrations, point_frames):
    """Use only the actual marked frames, with one set of landmarks per shot."""
    plan = defaultdict(list)
    for shot, fit in calibrations.items():
        if fit.inliers.sum() < 6:
            continue
        payload = payloads[str(shot)]
        frames = point_frames(payload)
        if frames is None:
            start = next((s["start"] for s in camera.segments if s["id"] == shot), None)
            if start is None:
                continue
            frames = [start] * len(fit.image_points)
        lines = cal.pitch_markings(fit.pitch, step=.15)
        for i in np.flatnonzero(fit.inliers):
            frame = frames[i]
            transform = camera.from_reference(frame)
            if transform is not None and camera.segment[frame] == shot:
                plan[frame].append((str(shot), int(i), transform @ fit.H_inv, fit.pitch_points[i], lines))
    return plan


def boot_edge(image, box):
    """Lowest supported foreground pixel connected to a leg, measured against nearby turf."""
    left, top, right, bottom = box
    w, h = right-left, bottom-top
    if h < 36 or w < 9:
        return None
    x0, x1 = round(left), round(right)
    y0, y1 = round(bottom-.29*h), round(bottom+.13*h)
    if x0 < 1 or y0 < 1 or x1 >= image.shape[1]-1 or y1 >= image.shape[0]-1:
        return None
    crop = image[y0:y1, x0:x1].astype(np.float32)
    below = crop[round(bottom+.06*h)-y0:].reshape(-1, 3)
    grass = below[_grass(below)]
    if not len(grass) or len(grass) < .8 * len(below):
        return None
    background = np.median(grass, axis=0)
    noise = np.median(np.linalg.norm(grass-background, axis=1))
    separated = np.linalg.norm(crop-background, axis=2) > max(32, noise*4.5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(separated.astype(np.uint8))
    candidates = []
    for label, (_, y, width, height, area) in enumerate(stats[1:], 1):
        # Ignore detached specks, broad painted lines and a partial lower leg.
        if y > .12*h or height < .12*h or area < .004*h*h or width > .86*w:
            continue
        edge = int(y0+y+height-1)
        if abs(edge-bottom) > .06*h:
            continue
        if np.sum(labels[y+height-2:y+height] == label) >= max(3, .042*h):
            candidates.append(edge)
    return max(candidates) if candidates else None


def foot_observations(image, row):
    """Return vertical evidence only. Preserve the horizontal body axis across strides."""
    shared = {tid for group in row.get("shared_boxes", ()) for tid in group["candidates"]}
    for track in row["tracks"]:
        tid = track["track_id"]
        if (tid in shared or track.get("association") != "primary" or (track.get("conf") or 0) < .4
                or track.get("frame_class") not in ("player", "goalkeeper")):
            continue
        left, top, right, bottom = track["xyxy"]
        band = bottom-.22*(bottom-top)
        if any(other["track_id"] != tid and min(right, x2) > max(left, x1) and bottom > y1 and band < y2
               for other in row["tracks"] for x1, y1, x2, y2 in [other["xyxy"]]):
            continue
        y = boot_edge(image, track["xyxy"])
        if y is not None:
            # A visible shoe may be moving. Limit the influence of either estimate.
            yield str(tid), round((bottom+y)*.5, 3)


def refine_frames(video, raw_dir, payloads, control):
    """Read the source sequentially. Keep the original calibration if the new fit is weaker."""
    from . import run

    raw = run.load_raw(raw_dir)
    fits, _ = run.build_calibrations(payloads, raw.camera)
    plan = alignment_plan(payloads, raw.camera, fits, run.point_frames)
    adjusted = deepcopy(payloads)
    proposed = defaultdict(list)
    feet = defaultdict(dict)
    usable = raw.camera.usable
    cap = cv2.VideoCapture(str(video))
    try:
        with (raw_dir / "frames.jsonl").open(encoding="utf-8") as stream:
            for f, line in enumerate(stream):
                control.check()
                row = json.loads(line)
                ok, image = cap.read()
                if not ok or f != row["frame"] or image.shape[:2] != (row["height"], row["width"]):
                    raise ValueError("Video and saved observations are not aligned.")
                for shot, i, transform, landmark, lines in plan.get(f, ()):
                    points = adjusted[shot]["image_points"]
                    update = refine_intersection(image, transform, landmark, points[i], lines)
                    if update is not None and update != points[i]:
                        points[i] = update
                        proposed[shot].append(i)
                if usable[f] and raw.camera.segment[f] in fits:
                    for tid, y in foot_observations(image, row):
                        feet[tid][str(f)] = y
                control.report("analytics", f+1, raw.n+1)
            if cap.read()[0]:
                raise ValueError("Source video continues after the saved observations.")
    finally:
        cap.release()
    revised, _ = run.build_calibrations(adjusted, raw.camera)
    accepted = {}
    for shot, indices in proposed.items():
        if len(indices) >= 2 and _accept_fit(fits[int(shot)], revised.get(int(shot))):
            accepted[shot] = indices
        else:
            adjusted[shot] = payloads[shot]
    return adjusted, dict(method=METHOD, landmarks_by_shot=accepted, marked_frames=sorted(plan), feet=feet)
