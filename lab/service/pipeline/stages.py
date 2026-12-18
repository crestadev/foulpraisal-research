"""Detector, appearance, tracker and team-colour stages. Real stages wrap the original application's modules in place.

Every stage carries a `provenance` dict. Stages that do not run a trained model say `kind: "scripted_synthetic"`, so a test double can never be
mistaken for model inference in an exported record.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from ..jersey.inference import sha256
from ..paths import original_ai_root

LAB = Path(__file__).resolve().parents[2]
DETECTOR_FLOOR = 0.10
BALL, GOALKEEPER, PLAYER, REFEREE = 0, 1, 2, 3
CLASS_NAMES = {BALL: "ball", GOALKEEPER: "goalkeeper", PLAYER: "player", REFEREE: "referee"}


class Detections(NamedTuple):
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    @staticmethod
    def empty():
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))


def original_modules_on_path():
    sys.dont_write_bytecode = True
    root = original_ai_root()
    for p in (LAB / "compat", root / "YOLO26", root / "ByteTrack", root / "scripts"):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    return root


def verified_weights(path, key):
    baseline = LAB / "baseline" / "results" / "env-check.json"
    expected = json.loads(baseline.read_text(encoding="utf-8"))["model_sha256"][key]
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"{key} checkpoint does not match the recorded SHA-256. Refusing to load it.")
    return digest


class YoloDetector:
    def __init__(self, weights=None, device=None, conf=DETECTOR_FLOOR):
        root = original_modules_on_path()
        weights = Path(weights) if weights else root / "using_models" / "yolo_detection" / "best.pt"
        digest = verified_weights(weights, "detector_best")
        from ultralytics import YOLO
        import ultralytics
        self.model, self.device, self.conf = YOLO(str(weights)), device, conf
        self.names = {int(k): v for k, v in self.model.names.items()}
        self.provenance = dict(kind="model", name="YOLO26 detector (ultralytics)", ultralytics=ultralytics.__version__, weights_sha256=digest,
                               hash_verified_against="env-check.json", classes=self.names, confidence_floor=conf)

    def detect(self, frame, index=None):
        r = self.model.predict(frame, conf=self.conf, verbose=False, device=self.device)[0]
        self.provenance["device"] = str(self.model.predictor.device)
        by_name = {v: k for k, v in CLASS_NAMES.items()}
        cls = np.array([by_name[self.names[int(c)]] for c in r.boxes.cls.cpu().numpy()], int)
        return Detections(r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32), cls)


class ScriptedDetector:
    """Returns detections from a caller-supplied function. This is not a model; its provenance says so."""

    def __init__(self, script, label="scripted detections for a synthetic test"):
        self.script = script
        self.provenance = dict(kind="scripted_synthetic", name=label)

    def detect(self, frame, index):
        out = self.script(index)
        return out if out is not None else Detections.empty()


class ReidEmbedder:
    """The original fine-tuned OSNet extractor. Hard-fails on the substitute CNN the original falls back to."""

    def __init__(self):
        root = original_modules_on_path()
        weights = root / "using_models" / "reid" / "osnet_x0_25_soccernet.pth"
        digest = verified_weights(weights, "reid_osnet_x0_25")
        import deep_reid_extractor
        from deep_reid_extractor import DeepReIDExtractor
        self.extractor = DeepReIDExtractor(weights_path=str(weights))
        if not deep_reid_extractor.TORCHREID_AVAILABLE or type(self.extractor.model).__name__ != "OSNet":
            raise RuntimeError("torchreid is unavailable: the extractor would fall back to a substitute CNN")
        self.provenance = dict(kind="model", name="OSNet x0.25 appearance extractor (torchreid)", backbone=type(self.extractor.model).__name__,
                               weights_sha256=digest, hash_verified_against="env-check.json", device=str(self.extractor.device))

    def embed(self, frame, xyxy):
        return np.asarray(self.extractor.extract(frame, xyxy), np.float32)


class ScriptedEmbedder:
    """Colour-histogram descriptor for tests. Not a trained model."""

    def __init__(self):
        self.provenance = dict(kind="scripted_synthetic", name="colour histogram descriptor for a synthetic test")

    def embed(self, frame, xyxy):
        feats = []
        for x1, y1, x2, y2 in np.asarray(xyxy, int):
            crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            h = cv2.calcHist([crop], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).ravel()
            feats.append(np.pad(h / max(h.sum(), 1), (0, 512 - 64)))
        return np.array(feats, np.float32).reshape(-1, 512)


class ByteTrackAssociator:
    """The original ByteTrack with appearance fusion, configured exactly as the original application configures it."""

    def __init__(self, frame_rate, w_iou=0.50, w_app=0.50, app_thresh=0.50):
        original_modules_on_path()
        from yolox.tracker.byte_tracker import BYTETracker, BaseTrack

        class Args:
            track_thresh, track_buffer, match_thresh, mot20 = 0.05, 180, 1.0, False
        BaseTrack._count = 0
        self.tracker = BYTETracker(Args(), frame_rate=frame_rate, w_iou=w_iou, w_app=w_app, app_thresh=app_thresh)
        self.provenance = dict(kind="algorithm", name="ByteTrack with appearance fusion", frame_rate=frame_rate, w_iou=w_iou, w_app=w_app,
                               app_thresh=app_thresh, track_thresh=0.05, track_buffer=180, match_thresh=1.0)

    def update(self, xyxy, conf, features, shape):
        h, w = shape[:2]
        if len(xyxy):
            dets = np.column_stack([xyxy, conf]).astype(np.float32)
            outputs = self.tracker.update(dets, [h, w], [h, w], det_features=features)
        else:
            outputs = self.tracker.update(np.empty((0, 5), np.float32), [h, w], [h, w], None)
        result = []
        for s in outputs:
            cur, smooth = getattr(s, "curr_feat", None), getattr(s, "smooth_feat", None)
            cosine = float(np.dot(cur, smooth)) if cur is not None and smooth is not None else None
            result.append(dict(track_id=int(s.track_id), xyxy=[float(v) for v in s.tlbr], appearance_cosine=cosine))
        return result


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def torso_colour(frame, xyxy):
    """Dominant non-background colour of the upper half of a box, as in the original team assigner. BGR or None."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0 or crop.shape[0] < 2:
        return None
    small = cv2.resize(crop[: crop.shape[0] // 2], (16, 16), interpolation=cv2.INTER_AREA)
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(small.reshape(-1, 3).astype(np.float32), 2, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(16, 16)
    corners = [int(labels[0, 0]), int(labels[0, -1]), int(labels[-1, 0]), int(labels[-1, -1])]
    return centres[1 - Counter(corners).most_common(1)[0][0]].astype(float)


def assign_teams(colours, classes):
    """Two colour clusters over outfield players' median torso colours. Team 0 means unassigned, never a silent default.

    Team numbers are arbitrary (the darker cluster is 1) and do not identify home or away.
    """
    out = {tid: dict(team=0, status="goalkeeper_not_assigned" if cls == "goalkeeper" else "not_a_player", margin=None) for tid, cls in classes.items()}
    medians = {tid: np.median(np.array(c), axis=0) for tid, c in colours.items() if c and classes.get(tid) == "player"}
    for tid, cls in classes.items():
        if cls == "player" and tid not in medians:
            out[tid]["status"] = "no_colour_sample"
    if len(medians) < 2:
        for tid in medians:
            out[tid]["status"] = "insufficient_tracks_for_two_teams"
        return out
    from sklearn.cluster import KMeans
    ids = list(medians)
    X = np.array([medians[t] for t in ids])
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    team_of = {int(c): rank + 1 for rank, c in enumerate(np.argsort(km.cluster_centers_.sum(1)))}
    d = np.linalg.norm(X[:, None] - km.cluster_centers_[None], axis=2)
    for i, tid in enumerate(ids):
        c = int(km.labels_[i])
        own, other = d[i, c], d[i, 1 - c]
        out[tid] = dict(team=team_of[c], status="assigned", margin=float((other - own) / (other + own)) if other + own > 0 else 0.0)
    return out
