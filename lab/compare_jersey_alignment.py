"""Read-only comparison of short jersey bursts from one authorized Lab analysis.

All arms use the same non-overlapping windows and the existing VisibleDigits rules.
The saved analysis remains the reference. An additional suggestion needs source
inspection and does not establish accuracy.
"""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from service.api.store import ALLOWED_EXTENSIONS, ID_RE, sha256_file
from service.jersey import visible


ARMS = ("center", "unaligned_mean", "aligned_mean", "aligned_median", "aligned_robust")
MIN_CORRELATION = .80


@dataclass
class Observation:
    frame: int
    time: float
    segment: int
    confidence: float
    green: np.ndarray


def _box(shape):
    h, w = shape
    x = max(2, round(w/2 - .125*h))
    return x, round(.205*h), w-x, round(.42*h)


def _peak(left, center, right):
    """Quadratic offset around an interior correlation maximum."""
    curvature = left - 2*center + right
    return .5*(left-right)/curvature if curvature < -1e-5 else 0.


def register(reference, other):
    """Estimate translation in native pixels. Reject ambiguous scale changes and boundary peaks."""
    h, w = reference.shape
    oh, ow = other.shape
    if abs(oh-h) > .1*h:
        return None
    x, y, right, bottom = _box(reference.shape)
    patch = reference[y:bottom, x:right]
    if min(patch.shape) < 6 or cv2.meanStdDev(patch)[1][0, 0] < 12:
        return None
    rx, ry = round(x+(ow-w)/2), round(y+.31*(oh-h))
    dx, dy = round(.12*h), round(.08*h)
    u, v = max(0, rx-dx), max(0, ry-dy)
    area = other[v:ry+bottom-y+dy, u:rx+right-x+dx]
    if any(a < b+2 for a, b in zip(area.shape, patch.shape)):
        return None
    scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (j, i) = cv2.minMaxLoc(scores)
    if peak < MIN_CORRELATION or not (0 < i < scores.shape[0]-1 and 0 < j < scores.shape[1]-1):
        return None
    px = j + _peak(scores[i, j-1], peak, scores[i, j+1]) + u-x
    py = i + _peak(scores[i-1, j], peak, scores[i+1, j]) + v-y
    return float(px), float(py)


def _translate(image, reference, dx, dy):
    # Bilinear sampling with no magnification or extrapolated strokes at the edges.
    h, w = reference.shape
    transform = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(image, transform, (w, h), dst=reference.copy(),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_TRANSPARENT)


def robust_mean(stack, median):
    """Downweight transient occlusions, then give consistent sharp edges more weight."""
    weights = []
    for sample in stack:
        difference = (sample - median) / 26.
        agree = np.maximum(0, 1 - difference**2)**2
        energy = cv2.GaussianBlur(cv2.Laplacian(sample, cv2.CV_32F)**2, (3, 3), .9)
        weights.append(agree * (1 + np.minimum(energy, 1600)/400))
    # Odd window sizes guarantee at least one observed median per pixel.
    return np.average(stack, axis=0, weights=np.stack(weights))


def fuse(burst):
    """Return matched controls and the mean absolute residual on the central shirt patch."""
    middle = len(burst)//2
    ref = burst[middle].green
    h, w = ref.shape
    aligned, unaligned = [ref], [ref]
    for index, item in enumerate(burst):
        g = item.green
        if index == middle:
            continue
        shift = register(ref, g)
        if shift is None:
            return None
        aligned.append(_translate(g, ref, *shift))
        unaligned.append(_translate(g, ref, (g.shape[1]-w)/2, .31*(len(g)-h)))
    aligned = np.stack(aligned).astype(np.float32)
    unaligned = np.stack(unaligned).astype(np.float32)
    median = np.median(aligned, axis=0)
    views = dict(center=ref, unaligned_mean=unaligned.mean(axis=0), aligned_mean=aligned.mean(axis=0),
                 aligned_median=median, aligned_robust=robust_mean(aligned, median))
    x, y, right, bottom = _box(ref.shape)
    residuals = [float(np.abs(s[1:, y:bottom, x:right] - s[0, y:bottom, x:right]).mean())
                 for s in (unaligned, aligned)]
    return views, residuals


class Bursts:
    """Reject cuts, gaps, duplicate observations and clipped or weak detections upstream of voting."""

    def __init__(self, size, fps, minimum_confidence):
        if size not in (3, 5) or not fps > 0:
            raise ValueError("Expected three or five frames and a positive frame rate.")
        self.size, self.max_gap, self.minimum = size, min(1.5/fps, .1), minimum_confidence
        self.queues = defaultdict(lambda: deque(maxlen=size))
        self.used = defaultdict(set)
        self.attempts = 0

    def push(self, tid, sample):
        queue = self.queues[tid]
        g = sample.green
        if not sample.confidence >= self.minimum or len(g) < 48 or not 16 <= g.shape[1] <= 1.1*len(g):
            queue.clear()
            return None
        if queue:
            prev = queue[-1][0]
            if (sample.frame != prev.frame+1 or sample.segment != prev.segment
                    or not 0 < sample.time-prev.time <= self.max_gap):
                queue.clear()
        key = hashlib.sha256(g[:round(.52*len(g))].tobytes()).digest()
        if key in self.used[tid] or any(k == key for _, k in queue):
            queue.clear()
            return None
        queue.append((sample, key))
        if len(queue) < self.size:
            return None
        self.attempts += 1
        burst = [s for s, _ in queue]
        result = fuse(burst)
        if result is None:
            return None
        self.used[tid].update(k for _, k in queue)
        queue.clear()
        return burst, result

def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(job):
    out = job / "out"
    info = _read(job/"job.json")
    if info["type"] != "analysis" or info["status"] != "succeeded":
        raise ValueError("Choose a completed Lab analysis.")
    video_id = info["video_id"]
    if not ID_RE.fullmatch(video_id):
        raise ValueError("Expected a Lab video ID.")
    video = job.parent.parent / "videos" / video_id
    meta = _read(video/"meta.json")
    if meta["id"] != video_id or meta["ext"] not in ALLOWED_EXTENSIONS or not meta.get("authorisation_acknowledged"):
        raise ValueError("Missing source authorization or mismatched video ID.")
    source = video / ("source" + meta["ext"])
    checks = _read(out/"checksums.json")
    for key in ("manifest.json", "raw/teams.json", "raw/frames.jsonl", "raw/jersey.json"):
        if sha256_file(out/key) != checks[key]:
            raise ValueError(f"Result checksum mismatch for {key}")
    manifest, raw = _read(out/"manifest.json"), _read(out/"raw/jersey.json")
    if not sha256_file(source) == meta["sha256"] == manifest["input"]["sha256"]:
        raise ValueError("The original recording and saved analysis differ.")
    if not raw.get(visible.MODE):
        raise ValueError("Select an analysis with visible digits enabled.")
    return source, manifest, raw, _read(out/"raw/teams.json")


def observations(source, path, manifest, people):
    timeline = manifest["timeline"]["t"]
    video = cv2.VideoCapture(str(source))
    try:
        with path.open(encoding="utf-8") as lines:
            for index, (stamp, line) in enumerate(zip(timeline, lines, strict=True)):
                ok, frame = video.read()
                row = json.loads(line)
                if (not ok or row["frame"] != index or abs(row["t"]-stamp) > .001
                        or frame.shape[:2] != (row["height"], row["width"])):
                    raise ValueError(f"Inconsistent source and observations at frame {index}.")
                for track in row["tracks"]:
                    tid = track["track_id"]
                    if tid not in people:
                        continue
                    people[tid]["frames"].append(index)
                    x, y, right, bottom = map(round, track["xyxy"])
                    if not (1 < x < right < row["width"]-1 and 1 < y < bottom < row["height"]-1):
                        continue
                    # The original optical reader uses only this channel.
                    g = frame[y:bottom, x:right, 1].copy()
                    yield tid, Observation(index, stamp, row["camera"]["segment"], track["conf"], g)
        if video.read()[0]:
            raise ValueError("The recording continues past the end of the observations.")
    finally:
        video.release()


def _summary(records, baseline, details):
    reads = {t: entry[visible.MODE] for t, entry in records.items()}
    suggestions = {t: v["number"] for t, v in reads.items() if v["status"] == "number"}

    def support(tid):
        return max(reads[tid]["support"], records[tid].get("visible_digits_alternate", {}).get("support", 0))

    result = dict(suggestions=suggestions,
                  retained=sum(suggestions.get(t) == n for t, n in baseline.items()),
                  additional=sorted(set(suggestions)-set(baseline)),
                  max_support_on_unresolved=max((support(t) for t in reads if t not in baseline), default=0))
    if details:
        result["tracks"] = {t: dict(number=v["number"], decision=v["status"], reason=v["reason"],
                                    strongest_support=support(t), frames=v["evidence_frames"])
                            for t, v in reads.items()}
    return result


def compare(job, size=3, details=False):
    source, manifest, raw, teams = _inputs(job)
    people = {int(t): dict(team=teams[t]["team"], frames=[]) for t in raw["tracks"]}
    saved = raw[visible.MODE]
    threshold = manifest["config"]["player_conf"]
    timeline = manifest["timeline"]
    if visible.VisibleDigits({}, [], threshold).finish({}) != saved:
        raise ValueError("Reader settings or fonts differ from the saved reference.")
    readers = {arm: visible.VisibleDigits(people, timeline["t"], threshold) for arm in ARMS}
    baseline = {t: r[visible.MODE]["number"] for t, r in raw["tracks"].items() if r[visible.MODE]["status"] == "number"}
    windows = Bursts(size, timeline["fps"], threshold)
    counts, errors = Counter(), []
    for tid, sample in observations(source, job/"out/raw/frames.jsonl", manifest, people):
        window = windows.push(tid, sample)
        if window is None:
            continue
        burst, (views, residuals) = window
        counts[tid] += 1
        errors.append(residuals)
        center = burst[size//2]
        for arm, green in views.items():
            crop = cv2.cvtColor(np.rint(green).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            readers[arm].observe(tid, center.frame, crop, center.confidence, False)

    if any(len(people[int(t)]["frames"]) != r["frames"] for t, r in raw["tracks"].items()):
        raise ValueError("Track observations do not match the saved jersey analysis.")
    results = {}
    for name, reader in readers.items():
        records = {str(t): {} for t in people}
        reader.finish(records)
        results[name] = _summary(records, baseline, details)
    return dict(scope="Local development only. No verified number labels. No saved suggestions changed.",
                track_count=len(people), reference=baseline, window_frames=size, matched_groups=len(errors),
                groups_on_unresolved=sum(c for t, c in counts.items() if str(t) not in baseline),
                rejected_alignments=windows.attempts-len(errors),
                mean_patch_error_before_after=np.mean(errors, axis=0).round(3).tolist() if errors else None,
                arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="Completed Lab job directory under data/jobs")
    parser.add_argument("--window", type=int, default=3, choices=(3, 5))
    parser.add_argument("--details", action="store_true", help="Also list per-track support and evidence centers")
    args = parser.parse_args()
    print(json.dumps(compare(args.job.resolve(), args.window, args.details), indent=2))
