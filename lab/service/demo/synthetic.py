"""Synthetic demonstration scene with known pitch trajectories and scripted detections.

Everything here is generated, not footage. Detections are scripted from the known geometry and are labelled `scripted_synthetic`
wherever they are used.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

FPS, W_PX, H_PX = 29.97, 640, 360
L, W = 105.0, 68.0
PITCH = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
PIXELS = np.float32([[60, 60], [580, 60], [620, 330], [20, 330]])
H = cv2.getPerspectiveTransform(PITCH, PIXELS)
START = np.array([[60, 15], [70, 25], [58, 35], [75, 45], [62, 52], [80, 20], [66, 40], [72, 58]], float)
VELOCITY = np.array([[2.5, .5], [-2, 1], [3, -.5], [-1.5, -1], [2, 0], [-2.5, .8], [1.2, -1.5], [-3, 0]])
SHIRT = [(40, 40, 220)] * 4 + [(220, 80, 40)] * 4
SHIFT = np.array([30.0, -10.0])
LANDMARKS = [[0, 0], [L, 0], [L, W], [0, W], [L / 2, 0], [L / 2, W]]


def _px(points, shift=0.0):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(-1, 2).astype(float) + shift


def _canvas(seed):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (H_PX, W_PX + 400, 3), dtype=np.uint8), (0, 0), 2.0)


def make_demo(folder, frames=120, cut=None, seed=1):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    canvases = (_canvas(seed), _canvas(seed + 50))
    times = np.arange(frames) / FPS

    def geometry(i):
        return (1, SHIFT, -float(i - cut)) if cut is not None and i >= cut else (0, np.zeros(2), -float(i))

    def feet(i):
        _, shift, pan = geometry(i)
        return _px(START + VELOCITY * times[i], shift) + [pan, 0]

    writer = cv2.VideoWriter(str(folder / "source.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W_PX, H_PX))
    script = []
    for i in range(frames):
        c, _, pan = geometry(i)
        frame = canvases[c][:, int(-pan):int(-pan) + W_PX].copy()
        boxes = []
        for k, (x, y) in enumerate(feet(i)):
            x1, x2, y1, y2 = int(x - 15), int(x + 15), int(y - 70), int(y)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 150, 60), -1)
            cv2.rectangle(frame, (x1 + 7, y1 + 5), (x2 - 7, y1 + 35), SHIRT[k], -1)
            cv2.rectangle(frame, (x1 + 9, y1 + 35), (x2 - 9, y2), (30, 30, 30), -1)
            cv2.rectangle(frame, (x1 + 10 + k % 3, y1 + 10), (x1 + 14 + k % 3, y1 + 24), (255, 255, 255), -1)
            boxes.append(dict(cls=2, conf=0.9, xyxy=[x - 15, y - 70, x + 15, y]))
        bx, by = feet(i)[0] + [18, -4]
        cv2.circle(frame, (int(bx), int(by)), 5, (255, 255, 255), -1)
        boxes.append(dict(cls=0, conf=0.9, xyxy=[bx - 5, by - 5, bx + 5, by + 5]))
        script.append(boxes)
        writer.write(frame)
    writer.release()
    (folder / "scripted_detections.json").write_text(json.dumps(script))
    truth = dict(fps=FPS, players=[dict(index=k, start_m=START[k].tolist(), velocity_m_s=VELOCITY[k].tolist(), speed_m_s=float(np.linalg.norm(VELOCITY[k])))
                                    for k in range(len(START))], cut_frame=cut)
    payloads = {"0": dict(image_points=_px(LANDMARKS).tolist(), pitch_points=LANDMARKS, court_length=L, court_width=W, frame_index=0)}
    if cut is not None:
        # Given on a frame ten frames into the second shot: a new shot is only confirmed a few frames after the cut.
        payloads["1"] = dict(image_points=(_px(LANDMARKS, SHIFT) + [-10.0, 0.0]).tolist(), pitch_points=LANDMARKS, court_length=L, court_width=W,
                             frame_index=cut + 10)
    return dict(frames=frames, fps=FPS, truth=truth, calibration_payloads=payloads)


def scripted_detector_from(folder):
    """A ScriptedDetector over the saved script. Its provenance states that the detections are scripted."""
    from ..pipeline.stages import Detections, ScriptedDetector
    script = json.loads((Path(folder) / "scripted_detections.json").read_text())

    def at(i):
        rows = script[i] if i < len(script) else []
        if not rows:
            return None
        return Detections(np.float32([r["xyxy"] for r in rows]), np.float32([r["conf"] for r in rows]), np.array([r["cls"] for r in rows]))

    return ScriptedDetector(at, "scripted detections from the known geometry of a synthetic demonstration scene")
