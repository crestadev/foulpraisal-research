"""Staged headless pipeline with disk-backed intermediate records.

Pass 1 decodes frame by frame (one frame in memory) and writes raw/frames.jsonl: detections, tracks, camera estimate. Pass 2 optionally
decodes again to read jerseys from the registered frame positions. Analytics then read the raw records, not the video, so a camera
segment can be recalibrated later with `reanalyse` without re-running any model. Memory grows with tracked boxes, not with frames.
"""
from __future__ import annotations

import json
import os
import platform
import threading
import time
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..jersey import inference as jr, visible
from ..jersey.comparison import primary_budget
from . import calibration as cal
from . import export
from . import movement as mv
from . import pan
from . import report as rp
from . import stages as st
from .camera import CameraConfig, CameraMotion, CameraTracker
from .contacts import ContactResolver
from .role_support import RoleEndpoints, referee_support
from .tracking import RoleVotes, shirt_chroma

SCHEMA = "foulpraisal-lab-output/1"
PEOPLE = ("player", "goalkeeper")


class Cancelled(Exception):
    pass


class Control:
    """Cooperative cancellation and progress reporting, checked once per frame."""

    def __init__(self, on_progress=None):
        self.cancel_event, self.on_progress = threading.Event(), on_progress

    def check(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def report(self, stage, done, total):
        if self.on_progress:
            self.on_progress(stage, done, total)


@dataclass
class PipelineConfig:
    player_conf: float = 0.40       # detector confidence settings of the original application, not jersey thresholds
    referee_conf: float = 0.40
    ball_conf: float = 0.12
    colour_every: int = 10
    colour_max: int = 12
    tracker_w_iou: float = 0.50
    tracker_w_app: float = 0.50
    tracker_app_thresh: float = 0.50
    jersey_arms: tuple = (1, 5, 25)
    jersey_full: bool = False
    visible_digits: bool = False
    jersey_batch: int = 64
    annotate: bool = True
    layers: tuple = ("boxes", "ids", "teams", "jersey", "camera", "motion")
    constant_fps: float | None = None
    pitch: tuple = (105.0, 68.0)
    movement: mv.MovementConfig = field(default_factory=mv.MovementConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)


def peak_memory_mb():
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 2 ** 20


def _num(v, digits=4):
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


class Timer:
    def __init__(self):
        self.seconds, self.calls = Counter(), Counter()

    def __call__(self, name):
        timer = self

        class Ctx:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                timer.seconds[name] += time.perf_counter() - self.t
                timer.calls[name] += 1
        return Ctx()


# ---------------------------------------------------------------- pass 1
def detect_and_track(video, raw_dir, timeline, detector, embedder, config, timer, control=None):
    control = control or Control()
    floor = detector.provenance.get("confidence_floor", 0.0)
    if min(config.player_conf, config.referee_conf, config.ball_conf) < floor:
        raise ValueError(f"Detection thresholds must be at least {floor:.2f} for this detector")
    if embedder is None and not isinstance(detector, st.ScriptedDetector):
        raise ValueError("Only the synthetic scene can supply scripted tracks")
    cap = cv2.VideoCapture(str(video))
    associator = None if embedder is None else st.ByteTrackAssociator(
        timeline.fps, config.tracker_w_iou, config.tracker_w_app, config.tracker_app_thresh)
    resolver = None
    if isinstance(detector, st.YoloDetector) and associator is not None and config.tracker_w_app > 0:
        resolver = ContactResolver(detector, embedder, config.player_conf, config.tracker_app_thresh)
        associator.provenance.update(contact_resolution=resolver.stats)
    camera = CameraTracker(config.camera)
    votes, colours, seen = defaultdict(lambda: RoleVotes(timeline.fps)), defaultdict(list), Counter()
    endpoints = defaultdict(RoleEndpoints)
    width = height = None
    index = 0
    with (raw_dir / "frames.jsonl").open("w", encoding="utf-8") as out:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            control.check()
            control.report("detect_and_track", index, timeline.n)
            if index >= timeline.n:
                raise ValueError("The video has more frames than its timeline")
            height, width = frame.shape[:2]
            with timer("detect"):
                d = detector.detect(frame, index)
            ball, best = None, -1.0
            for b, s, c in zip(d.xyxy, d.conf, d.cls):
                if c == st.BALL and s >= config.ball_conf and s > best:
                    best, ball = float(s), dict(xyxy=[round(float(v), 1) for v in b], conf=round(float(s), 4))
            humans = np.isin(d.cls, [st.PLAYER, st.GOALKEEPER, st.REFEREE])
            primary = humans & (d.conf >= np.where(d.cls == st.REFEREE, config.referee_conf, config.player_conf))
            keep = np.flatnonzero(primary)
            if associator is not None:
                weak = np.flatnonzero(humans & ~primary & (d.conf >= st.DETECTOR_FLOOR))
                keep = np.concatenate((keep, weak))
            h_xyxy, h_conf = d.xyxy[keep], d.conf[keep]
            strong = primary[keep]
            # Register background before association to predict in this frame's view.
            with timer("camera"):
                cam = camera.update(frame, h_xyxy[strong].tolist())
            if associator is None:
                # The demo generator writes the same players in fixed order on every frame.
                outputs = [dict(track_id=int(i) + 1, xyxy=d.xyxy[i].tolist(), appearance_cosine=None,
                                detection=j, association="scripted") for j, i in enumerate(keep)]
            else:
                with timer("appearance"):
                    feats = embedder.embed(frame, h_xyxy[strong]) if strong.any() else None
                    shirts = None
                    if config.tracker_w_app > 0:
                        shirts = [shirt_chroma(frame[max(y, 0):max(bottom, 0), max(x, 0):max(right, 0)])
                                  for x, y, right, bottom in np.rint(h_xyxy).astype(int)]
                with timer("track"):
                    outputs = associator.update(h_xyxy, h_conf, feats, d.cls[keep], strong, cam,
                                                image_width=width, shirts=shirts, image=frame)
            records = []
            for o in outputs:
                j = o["detection"]
                cls = st.CLASS_NAMES[int(d.cls[keep[j]])]
                votes[o["track_id"]].observe(index, cls, strong[j])
                if associator is not None and config.tracker_w_app > 0:
                    # Primary boxes precede all weak boxes in keep. Never learn
                    # an appearance from a recovery or an unresolved contact.
                    clear = strong[j] and not any(j == ix for ix, _, _ in associator.shared)
                    feature = feats[j] if clear and feats is not None else None
                    endpoints[o["track_id"]].observe(index, o["xyxy"], feature, shirts[j])
                if cls == "player" and strong[j]:
                    seen[o["track_id"]] += 1
                    if seen[o["track_id"]] % config.colour_every == 1 and len(colours[o["track_id"]]) < config.colour_max:
                        with timer("colour"):
                            c = st.torso_colour(frame, o["xyxy"])
                        if c is not None:
                            colours[o["track_id"]].append(c.tolist())
                records.append(dict(track_id=o["track_id"], frame_class=cls, conf=_num(h_conf[j]), detection_index=int(keep[j]),
                                    association=o["association"], iou=_num(st.iou(o["xyxy"], h_xyxy[j])),
                                    xyxy=[round(v, 1) for v in o["xyxy"]], appearance_cosine=_num(o["appearance_cosine"])))
            shared = [dict(detection_index=int(keep[j]), candidates=ids, withheld=withheld)
                      for j, ids, withheld in associator.shared] if associator else []
            row = dict(
                frame=index, t=round(float(timeline.t[index]), 6), width=width, height=height,
                camera=dict(offset=[_num(v, 3) for v in cam["offset"]], state=cam["state"], event=cam["event"], segment=int(cam["segment"]),
                            confidence=_num(cam["confidence"], 3), inliers=int(cam["inliers"]), uncertainty_px=_num(cam["uncertainty"], 3),
                            h=None if cam["h"] is None else [float(f"{v:.10g}") for v in cam["h"]]),
                shared_boxes=shared,
                detections=[dict(cls=st.CLASS_NAMES[int(c)], conf=round(float(s), 4), xyxy=[round(float(v), 1) for v in b])
                            for b, s, c in zip(d.xyxy, d.conf, d.cls)], tracks=records, ball=ball)
            if resolver:
                with timer("resolve_contacts"):
                    row = resolver.advance(row, resolver.proposals(row, frame, associator.tracks))
            if row is not None:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            index += 1
        if resolver and index:
            out.write(json.dumps(resolver.advance(), allow_nan=False) + "\n")
    cap.release()
    if index != timeline.n:
        raise ValueError(f"Decoded {index} frames but the timeline has {timeline.n}")
    motion = camera.finish()
    decisions = {tid: v.resolve() for tid, v in votes.items()}
    support = referee_support(endpoints, votes, motion, timeline.fps, config.tracker_app_thresh)
    for tid in support:
        decisions[tid] = ("referee", "matching_official_fragments")
    classes = {tid: cls for tid, (cls, _) in decisions.items()}
    teams = st.assign_teams(colours, classes)
    for tid, t in teams.items():
        t.update(cls=classes[tid], colour_samples=len(colours.get(tid, [])),
                 primary_votes=dict(votes[tid].primary), role_reason=decisions[tid][1])
        if tid in support:
            t["supporting_official_tracks"] = support[tid]
    (raw_dir / "teams.json").write_text(json.dumps({str(k): v for k, v in teams.items()}, indent=1, allow_nan=False))
    (raw_dir / "camera_segments.json").write_text(json.dumps(motion.segments, indent=1))
    return dict(frames=index, width=width, height=height, tracks=len(classes),
                association=associator.provenance if associator else None)


def reregister_camera(video, raw_dir, config=PipelineConfig(), control=None):
    """Re-run only the camera registration over the saved player boxes and rewrite the camera records. No model is run."""
    control = control or Control()
    raw_dir = Path(raw_dir)
    src, tmp = raw_dir / "frames.jsonl", raw_dir / "frames.jsonl.tmp"
    camera = CameraTracker(config.camera)
    cap = cv2.VideoCapture(str(video))
    try:
        with src.open(encoding="utf-8") as f, tmp.open("w", encoding="utf-8") as out:
            for line in f:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("The video has fewer frames than the saved records")
                control.check()
                r = json.loads(line)
                cam = camera.update(frame, [t["xyxy"] for t in r["tracks"]])
                r["camera"] = dict(offset=[_num(v, 3) for v in cam["offset"]], state=cam["state"], event=cam["event"], segment=int(cam["segment"]),
                                   confidence=_num(cam["confidence"], 3), inliers=int(cam["inliers"]), uncertainty_px=_num(cam["uncertainty"], 3),
                                   h=None if cam["h"] is None else [float(f"{v:.10g}") for v in cam["h"]])
                out.write(json.dumps(r, allow_nan=False) + "\n")
        motion = camera.finish()
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
    os.replace(tmp, src)
    (raw_dir / "camera_segments.json").write_text(json.dumps(motion.segments, indent=1))
    return motion


# ---------------------------------------------------------------- raw records
@dataclass
class Raw:
    n: int
    width: int
    height: int
    camera: CameraMotion
    tracks: dict
    ball_frames: list
    ball_centres: list
    geometry: dict | None = None
    pan_evidence: dict | None = None


def load_raw(raw_dir):
    raw_dir = Path(raw_dir)
    teams = json.loads((raw_dir / "teams.json").read_text())
    segments = json.loads((raw_dir / "camera_segments.json").read_text())
    tracks = {int(k): dict(cls=v["cls"], team=v["team"], team_status=v["status"], frames=array("l"),
                           boxes=array("f"), conf=array("f"), shared=array("b"), contact=array("b"))
              for k, v in teams.items()}
    offsets, states, events, segs, conf, inl, unc, mats = [], [], [], [], [], [], [], []
    ball_frames, ball_centres, width, height = [], [], 0, 0
    with (raw_dir / "frames.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            width, height, c = r["width"], r["height"], r["camera"]
            offsets.append([np.nan if v is None else v for v in c["offset"]])
            if "h" in c:
                mats.append(np.full(9, np.nan) if c["h"] is None else c["h"])
            states.append(c["state"]); events.append(c["event"]); segs.append(c["segment"]); conf.append(c["confidence"] or 0.0)
            inl.append(c["inliers"]); unc.append(np.nan if c["uncertainty_px"] is None else c["uncertainty_px"])
            disputed = {box["detection_index"] for box in r.get("shared_boxes", ())}
            for t in r["tracks"]:
                tr = tracks[t["track_id"]]
                tr["frames"].append(r["frame"])
                tr["shared"].append(t.get("detection_index") in disputed)
                tr["contact"].append(t.get("association") == "contact")
                tr["boxes"].extend(t["xyxy"])
                tr["conf"].append(t["conf"] if t["conf"] is not None else float("nan"))
            if r["ball"]:
                x1, y1, x2, y2 = r["ball"]["xyxy"]
                ball_frames.append(r["frame"]); ball_centres.append([(x1 + x2) / 2, (y1 + y2) / 2])
    # Records written before the homography model carry offsets only; CameraMotion then derives translations from them.
    matrix = np.array(mats, float).reshape(-1, 3, 3) if len(mats) == len(states) and mats else None
    motion = CameraMotion(np.array(offsets, float).reshape(-1, 2), states, events, np.array(segs, int), np.array(conf), np.array(inl),
                          np.array(unc, float), segments, matrix)
    evidence = raw_dir / "geometry.json"
    geometry = json.loads(evidence.read_text(encoding="utf-8")) if evidence.is_file() else None
    if geometry:
        for key, observations in geometry.pop("feet").items():
            track = tracks[int(key)]
            track["boot_y"] = np.array([observations.get(str(f), np.nan) for f in track["frames"]])
    drift = raw_dir / "pan.json"
    evidence = json.loads(drift.read_text(encoding="utf-8")) if drift.is_file() else None
    edge = raw_dir / "touchline.json"
    if edge.is_file():
        if evidence is None:
            raise ValueError("Touchline refinement needs the saved camera drift correction.")
        evidence["touchline"] = json.loads(edge.read_text(encoding="utf-8"))
    return Raw(len(states), width, height, motion, tracks, ball_frames, ball_centres, geometry, evidence)


# ---------------------------------------------------------------- pass 2
def read_jerseys(video, raw, reader, config, timer, control=None, *, timeline=None):
    """Offline, registered frame positions over each complete tracklet. Predictions are advisory and never touch track identifiers."""
    control = control or Control()
    people = {tid: t for tid, t in raw.tracks.items() if t["cls"] in PEOPLE and len(t["frames"])}
    visual = None
    if config.visible_digits:
        if timeline is None:
            raise ValueError("Visible digits require the source timeline.")
        visual = visible.VisibleDigits(people, timeline.t, config.player_conf)
    needed, rows, sums, counts = defaultdict(list), defaultdict(dict), {}, Counter()
    positions = {}
    keep_positions = {}
    for tid, t in people.items():
        n = len(t["frames"])
        positions[tid] = {int(a): jr.positions_for(n, int(a)) for a in config.jersey_arms}
        keep_positions[tid] = {p for v in positions[tid].values() for p in v}
        wanted = range(n) if config.jersey_full or visual else keep_positions[tid]
        for p in wanted:
            needed[t["frames"][p]].append((tid, p))
        if config.jersey_full:
            sums[tid] = np.zeros(reader.model.numbers)
    pending, scored, full_positions = [], 0, defaultdict(list)

    def flush():
        nonlocal scored
        if not pending:
            return
        with timer("jersey"):
            logits = reader.model.number_logits([c for _, _, c in pending], config.jersey_batch, bgr=True)
        scored += len(pending)
        for (tid, p, _), row in zip(pending, logits):
            if p in keep_positions[tid]:
                rows[tid][p] = row
            if config.jersey_full:
                e = np.exp(row.astype(np.float64) - row.max())
                sums[tid] += e / e.sum()
                counts[tid] += 1
                full_positions[tid].append(p)
        pending.clear()

    cap = cv2.VideoCapture(str(video))
    index = 0
    last = max(needed, default=-1)
    while index <= last:
        ok, frame = cap.read()
        if not ok:
            break
        control.check()
        control.report("jersey", index, last)
        for tid, p in needed.get(index, ()):
            x1, y1, x2, y2 = (int(round(v)) for v in people[tid]["boxes"][4 * p:4 * p + 4])
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.shape[0] < 2 or crop.shape[1] < 2:
                continue
            if visual:
                clipped = x1 <= 1 or y1 <= 1 or x2 >= frame.shape[1]-1 or y2 >= frame.shape[0]-1
                visual.observe(tid, index, crop, people[tid]["conf"][p], clipped)
            if config.jersey_full or p in keep_positions[tid]:
                pending.append((tid, p, crop.copy()))
        if len(pending) >= config.jersey_batch:
            flush()
        index += 1
    flush()
    cap.release()
    if visual and index <= last:
        raise ValueError("Video ended before the last tracked shirt observation.")
    out = {}
    for tid, t in people.items():
        per_arm = {}
        for arm, pos in positions[tid].items():
            have = [p for p in pos if p in rows[tid]]
            if not have:
                per_arm[str(arm)] = dict(status="unavailable", reason="no_valid_crop")
                continue
            res = reader.result_from_logits(np.stack([rows[tid][p] for p in have]), have, len(t["frames"]), arm, "offline_registered")
            d = res.to_dict()
            d["crops_missing"] = len(pos) - len(have)
            per_arm[str(arm)] = {k: v for k, v in d.items() if k not in ("model", "notice", "published_evidence")}
        if config.jersey_full and counts[tid]:
            res = reader.result_from_logits(None, full_positions[tid], len(t["frames"]), "full", "offline_full", probabilities=sums[tid] / counts[tid])
            d = res.to_dict()
            d["crops_missing"] = len(t["frames"]) - counts[tid]
            per_arm["full"] = {k: v for k, v in d.items() if k not in ("model", "notice", "published_evidence")}
        elif config.jersey_full:
            per_arm["full"] = dict(status="unavailable", reason="no_valid_crop")
        out[str(tid)] = dict(frames=len(t["frames"]), class_=t["cls"], arms=per_arm)
    readings = dict(model=reader.model.description(), mode="offline_registered", notice=jr.GENERALIZATION_NOTICE,
                    published_evidence=jr.published_evidence(reader.model.spec), thresholds=dict(low=reader.low, high=reader.high),
                    advisory=True, overwrites_track_id=False, crops_scored=scored, tracks=out)
    if visual:
        readings[visible.MODE] = visual.finish(out)
        readings["advisory_budget"] = visible.MODE
    return readings


# ---------------------------------------------------------------- analytics
def point_frames(payload):
    """The frame each image point was clicked on, or None when the points are already in the reference coordinates of their shot."""
    n = len(payload["image_points"])
    if payload.get("frame_indices") is not None:
        frames = [int(f) for f in payload["frame_indices"]]
        if len(frames) != n:
            raise cal.CalibrationError("length_mismatch", "frame_indices and image_points must have the same length")
        return frames
    if payload.get("frame_index") is not None:
        return [int(payload["frame_index"])] * n
    return None


def reference_payload(payload, camera=None, segment=None):
    """The payload with its image points in the reference coordinates of its shot.

    Points may be clicked on any usable frames of the shot (frame_indices, one per point, or frame_index for all), so landmarks that
    come into view at different moments of a panning shot can be combined. The camera registration carries them to the shot's first
    frame, and one homography serves the whole shot. Without frame information the points are taken to be on the first frame.
    """
    frames = point_frames(payload) if camera is not None else None
    if frames is None:
        return payload
    for frame in sorted(set(frames)):
        if not 0 <= frame < len(camera.state):
            raise cal.CalibrationError("frame_out_of_range", f"frame {frame} is not in this video")
        if segment is not None and int(camera.segment[frame]) != int(segment):
            raise cal.CalibrationError("frame_in_other_shot", f"frame {frame} belongs to shot {int(camera.segment[frame])}, not shot {segment}")
        if not camera.usable[frame]:
            raise cal.CalibrationError("frame_unusable", f"the camera position is not known on frame {frame} ({camera.state[frame]}), choose another frame")
    pts = np.asarray(payload["image_points"], float).reshape(-1, 2)
    return dict(payload, image_points=camera.map_to_reference(frames, pts).tolist())


def shot_payloads(payload, camera):
    """A calibration marked on one frame before the analysis, keyed by the shot that frame turned out to belong to."""
    frame = (point_frames(payload) or [0])[0]
    return {str(int(camera.segment[frame]) if 0 <= frame < len(camera.segment) else 0): payload}


def build_calibrations(payloads, camera=None):
    """payloads: {segment: payload}. Invalid ones are excluded, with the reason recorded, and that segment stays uncalibrated."""
    cals, info = {}, {}
    for seg, payload in (payloads or {}).items():
        try:
            c = cal.calibration_from_payload(reference_payload(payload, camera, seg))
            cals[int(seg)] = c
            frames = point_frames(payload)
            info[str(seg)] = dict(status="calibrated", assessment=cal.assess(c), calibration=c.to_dict(), frames_marked=sorted(set(frames)) if frames else None)
        except cal.CalibrationError as e:
            info[str(seg)] = dict(status="invalid", code=e.code, message=str(e))
        except (KeyError, TypeError, ValueError, IndexError) as e:
            info[str(seg)] = dict(status="invalid", code="bad_payload", message=str(e))
    return cals, info


def _foot_points(boxes):
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]]).astype(float)


def analyse_raw(raw, timeline, payloads, config, jersey=None):
    cals, info = build_calibrations(payloads, raw.camera)
    tracks = {tid: dict(team=t["team"], frames=np.asarray(t["frames"], dtype=np.int64),
                        foot_px=_foot_points(t["boxes"]), boot_y=t.get("boot_y"),
                        shared=t.get("shared"), contact=t.get("contact"))
              for tid, t in raw.tracks.items() if t["cls"] in PEOPLE and len(t["frames"])}
    ball = dict(frames=np.array(raw.ball_frames, int), centre_px=np.array(raw.ball_centres, float).reshape(-1, 2)) if raw.ball_frames else None
    pitch = (next(iter(cals.values())).pitch.length, next(iter(cals.values())).pitch.width) if cals else config.pitch
    samples = {}
    pitch_camera, correction = pan.for_pitch(raw.camera, raw.pan_evidence, cals)
    report = rp.analyse_match(timeline, tracks, pitch_camera, cals, ball, config.movement, pitch=pitch, samples_out=samples)
    if correction:
        report["pan"] = correction
    if raw.geometry:
        report["geometry"] = dict(raw.geometry, boot_observations=sum(int(s["boot_used"].sum()) for s in samples.values()))
    report["calibration"] = dict(mode="calibrated" if cals else "uncalibrated", segments=info,
                                 note="A calibration holds for one shot. It is carried to every frame of that shot by the camera registration. "
                                      "Shots without a calibration report null physical measurements.")
    classes = Counter(t["cls"] for t in raw.tracks.values() if len(t["frames"]))
    report["tracking"] = dict(frames=raw.n, person_tracks=len(tracks), referee_tracks=classes.get("referee", 0), goalkeeper_tracks=classes.get("goalkeeper", 0),
                              ball_frames_detected=len(raw.ball_frames),
                              team_tracks={str(k): sum(1 for t in tracks.values() if int(t["team"] or 0) == k) for k in (1, 2, 0)})
    report["motion_coverage"] = dict(
        observations=sum(len(s["frames"]) for s in samples.values()),
        speeds=sum(int(np.isfinite(s["speed_kmh"]).sum()) for s in samples.values()),
        distances=sum(int(np.isfinite(s["cumulative_distance_m"]).sum()) for s in samples.values()),
        identity_uncertain=sum(s["reason"].count("identity_uncertain") for s in samples.values()),
        feet_occluded=sum(s["reason"].count("feet_occluded") for s in samples.values()),
        extrapolated=sum(sum(reason == "extrapolated" for reason in s["reason"]) for s in samples.values()))
    if jersey:
        arm = primary_budget({a for track in jersey["tracks"].values() for a in track["arms"]})
        for pid, row in report["players"].items():
            j = jersey["tracks"].get(pid)
            r = (j or {}).get("arms", {}).get(arm)
            row["jersey_advisory"] = None if not r else {k: r.get(k) for k in ("status", "number", "candidate_number", "confidence", "frame_budget", "mode")}
            if visible.MODE in jersey:
                row["jersey_reference"] = row["jersey_advisory"]
                reading = (j or {}).get(visible.MODE, {})
                row["jersey_advisory"] = {k: v for k, v in reading.items() if k != "vote_log"}
        report["jersey"] = dict(model=jersey["model"], mode=jersey["mode"], thresholds=jersey["thresholds"], notice=jersey["notice"],
                                advisory=True, advisory_budget=arm, overwrites_track_id=False, tracks=len(jersey["tracks"]))
        if visible.MODE in jersey:
            report["jersey"].update(advisory_budget=visible.MODE, reference_budget=arm, visible_digits=jersey[visible.MODE])
    else:
        report["jersey"] = dict(status="not_run")
    return report, samples


def reanalyse(out_dir, payloads, config=PipelineConfig(), timeline=None, *, report_meta=None):
    """Recompute every statistic and export from the saved raw records with new per-segment calibrations. No model is run."""
    out = Path(out_dir)
    raw = load_raw(out / "raw")
    manifest = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    t = np.array(manifest["timeline"]["t"]) if manifest.get("timeline") else None
    timeline = timeline or (mv.Timeline.from_timestamps(t) if t is not None else mv.Timeline.from_fps(config.constant_fps, raw.n))
    jersey = json.loads((out / "raw" / "jersey.json").read_text()) if (out / "raw" / "jersey.json").exists() else None
    report, samples = analyse_raw(raw, timeline, payloads, config, jersey)
    with export.revision(out) as stage:
        export.write_all(stage, report, raw, samples, jersey, raw_dir=out / "raw")
        if report_meta is not None:
            (stage / "report_meta.json").write_text(json.dumps(report_meta, indent=1))
        elif (out / "report_meta.json").exists():
            # A headless rewrite cannot certify a Lab calibration.
            (stage / "report_meta.json").write_text("{}")
        if manifest.get("stages"):
            manifest["stages"]["calibration"] = report["calibration"]["mode"]
            manifest["stages"]["movement"] = mv.ESTIMATOR
            manifest.setdefault("config", {})["movement"] = config.movement.__dict__
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False))
    return report


# ---------------------------------------------------------------- driver
def run_pipeline(video, out_dir, detector, embedder, config=PipelineConfig(), jersey_reader=None, calibrations=None, timeline=None, control=None,
                 pre_calibration=None, *, defer_checksums=False):
    """calibrations: {segment: payload}. pre_calibration: one payload marked on a single frame before the shots were known. It becomes
    the calibration of the shot holding that frame, unless calibrations already has one for that shot."""
    control = control or Control()
    started, timer = time.perf_counter(), Timer()
    out = Path(out_dir)
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with timer("timeline"):
        if timeline is None:
            if config.constant_fps:
                timeline = mv.Timeline.from_fps(config.constant_fps, int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT)))
            else:
                timeline = mv.video_timeline(video)
    with timer("pass1"):
        summary = detect_and_track(video, raw_dir, timeline, detector, embedder, config, timer, control)
    raw = load_raw(raw_dir)
    if pre_calibration:
        calibrations = {**shot_payloads(pre_calibration, raw.camera), **{str(k): v for k, v in (calibrations or {}).items()}}
    jersey = None
    if jersey_reader is not None:
        with timer("pass2_jersey"):
            jersey = read_jerseys(video, raw, jersey_reader, config, timer, control, timeline=timeline)
        (raw_dir / "jersey.json").write_text(json.dumps(jersey, indent=1, allow_nan=False, default=float))
    control.check()
    control.report("analytics", 0, 1)
    with timer("analytics"):
        report, samples = analyse_raw(raw, timeline, calibrations, config, jersey)
    with timer("export"):
        export.write_all(out, report, raw, samples, jersey)
    if config.annotate:
        with timer("annotated_video"):
            export.annotated_video(video, out, raw, timeline, jersey, report, config.layers, control, build_calibrations(calibrations, raw.camera)[0])
    gpu = None
    try:
        import torch
        gpu = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None
    except ImportError:
        pass
    frames = max(summary["frames"], 1)
    manifest = dict(
        schema=SCHEMA, input=dict(sha256=jr.sha256(video), frames=summary["frames"], width=summary["width"], height=summary["height"]),
        timeline=dict(fps=timeline.fps, irregular=timeline.irregular, warnings=list(timeline.warnings), t=[round(float(v), 6) for v in timeline.t]),
        stages=dict(detector=detector.provenance, appearance=embedder.provenance if embedder is not None else None,
                    tracker=st.ByteTrackAssociator.__name__ if embedder is not None else "scripted_synthetic",
                    association=summary["association"],
                    camera="keyframe-chained homography registration per shot (service.pipeline.camera)",
                    calibration=report["calibration"]["mode"], movement=mv.ESTIMATOR, jersey=jersey["model"] if jersey else None),
        processing=dict(total_seconds=round(time.perf_counter() - started, 3), seconds={k: round(v, 3) for k, v in timer.seconds.items()},
                        ms_per_frame={k: round(1000 * v / frames, 3) for k, v in timer.seconds.items() if k in ("detect", "appearance", "track", "camera", "colour")},
                        peak_process_memory_mb=round(peak_memory_mb(), 1), peak_gpu_allocated_mb=None if gpu is None else round(gpu, 1),
                        python=platform.python_version(), frames_resident_at_once=2),
        config=dict(player_conf=config.player_conf, referee_conf=config.referee_conf, ball_conf=config.ball_conf, jersey_arms=list(config.jersey_arms),
                    jersey_full=config.jersey_full, visible_digits=config.visible_digits,
                    movement=config.movement.__dict__, camera=config.camera.__dict__))
    if jersey and visible.MODE in jersey:
        manifest["stages"][visible.MODE] = jersey[visible.MODE]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False, default=float))
    if not defer_checksums:
        export.write_manifest_hashes(out)
    return dict(manifest=manifest, report=report, calibrations=calibrations)
