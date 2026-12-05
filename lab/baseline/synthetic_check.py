"""Synthetic checks of the original pipeline modules, run in place from the read-only reference tree.

Every input is generated with known ground truth. Results describe the behaviour of the original code under
controlled conditions. They are not detection or tracking accuracy on football footage.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import original_ai_root
ORIGINAL = original_ai_root()
sys.path[:0] = [str(LAB / "compat"), str(ORIGINAL / "YOLO26"), str(ORIGINAL / "ByteTrack"), str(ORIGINAL / "scripts")]

import cv2
import numpy as np

FPS = 25.0
L, W = 105.0, 68.0
PITCH_CORNERS = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
PIXEL_CORNERS = np.float32([[420, 300], [1500, 300], [1850, 1000], [70, 1000]])
H_TRUE = cv2.getPerspectiveTransform(PITCH_CORNERS, PIXEL_CORNERS)


def to_pixels(points):
    pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H_TRUE).reshape(-1, 2)


def tracker_identity_test():
    from yolox.tracker.byte_tracker import BYTETracker

    class Args:
        track_thresh, track_buffer, match_thresh, mot20 = 0.05, 180, 1.0, False

    rng = np.random.default_rng(5)
    n_ids, frames, dim = 8, 150, 512
    emb = rng.normal(size=(n_ids, dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    start = rng.uniform([100, 200], [1700, 900], (n_ids, 2))
    velocity = rng.uniform(-6, 6, (n_ids, 2))
    # Two pairs are forced to cross so that motion alone is ambiguous.
    start[1], velocity[1] = start[0] + [300, 0], [-(velocity[0][0] + 6), velocity[0][1]]
    tracker = BYTETracker(Args(), frame_rate=25, w_iou=.5, w_app=.5, app_thresh=.5)
    assigned, detected = {}, 0
    for t in range(frames):
        centres = start + velocity * t
        keep = [i for i in range(n_ids) if rng.random() > .08]
        boxes = np.array([[*(centres[i] - [20, 50]), *(centres[i] + [20, 50])] for i in keep], np.float32)
        dets = np.column_stack([boxes, np.full(len(keep), .9)]).astype(np.float32) if keep else np.empty((0, 5), np.float32)
        feats = np.array([emb[i] + rng.normal(scale=.05, size=dim) for i in keep], np.float32) if keep else None
        outputs = tracker.update(dets, [1080, 1920], [1080, 1920], det_features=feats)
        detected += len(keep)
        for s in outputs:
            tl = s.tlbr
            for j, i in enumerate(keep):
                iw = min(tl[2], boxes[j][2]) - max(tl[0], boxes[j][0])
                ih = min(tl[3], boxes[j][3]) - max(tl[1], boxes[j][1])
                if iw > 0 and ih > 0 and iw * ih / (40 * 100) > .5:
                    assigned.setdefault(i, []).append(int(s.track_id))
    switches = sum(sum(a != b for a, b in zip(ids, ids[1:])) for ids in assigned.values())
    return dict(identities=n_ids, frames=frames, detections=detected, matched_outputs=sum(map(len, assigned.values())),
                id_switches=switches, track_ids_per_identity={str(k): len(set(v)) for k, v in sorted(assigned.items())})


def camera_test():
    from camera_movement_estimator import CameraMovementEstimator
    rng = np.random.default_rng(2)
    canvas = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920 + 800, 3), dtype=np.uint8), (0, 0), 2.0)
    results = {}
    for name, step in (("pan_8_px_per_frame", 8), ("pan_3_px_per_frame", 3)):
        frames = [np.ascontiguousarray(canvas[:, i * step:i * step + 1920]) for i in range(60)]
        movement = np.array(CameraMovementEstimator(frames[0]).get_camera_movement(frames), float)[1:]
        true = np.full(len(movement), -float(step))
        results[name] = dict(true_total_dx=float(true.sum()), estimated_total_dx=float(movement[:, 0].sum()),
                             mean_abs_error_per_frame=float(np.abs(movement[:, 0] - true).mean()),
                             frames_reported_as_zero=int((np.hypot(*movement.T) == 0).sum()), frames=len(movement),
                             estimated_total_dy=float(movement[:, 1].sum()))
    return results


def projection_test():
    import track_video
    from view_transformer import ViewTransformer
    rng = np.random.default_rng(9)
    truth = rng.uniform([2, 2], [L - 2, W - 2], (300, 2))
    pixels = to_pixels(truth)

    def errors(vt):
        got, rejected = [], 0
        for p, t in zip(pixels, truth):
            out, _ = vt.transform_point_validated(p)
            if out is None:
                rejected += 1
            else:
                got.append(np.hypot(out[0] - t[0], out[1] - t[1]))
        e = np.array(got) if got else np.array([np.nan])
        return dict(rejected=rejected, of=len(truth), mean_error_m=float(np.nanmean(e)), max_error_m=float(np.nanmax(e)))

    out = {}
    # Registry-style: corners in the order the transformer expects (bottom-left, top-left, top-right, bottom-right).
    registry = PIXEL_CORNERS[[3, 0, 1, 2]]
    out["registry_order_exact_corners"] = errors(ViewTransformer(registry, W, L))
    # The calibration page lists corners as top-left, top-right, bottom-left, bottom-right.
    page = {"image_points": PIXEL_CORNERS[[0, 1, 3, 2]].tolist(), "pitch_points": PITCH_CORNERS[[0, 1, 3, 2]].tolist(),
            "court_width": W, "court_length": L}
    cal = track_video._calibration_from_backend(page)
    out["backend_path_4_points_page_click_order"] = errors(ViewTransformer(cal["pixel_vertices"], cal["court_width"], cal["court_length"]))
    centre = [L / 2, W / 2]
    six = dict(page, pitch_points=page["pitch_points"] + [centre, [11, W / 2]],
               image_points=page["image_points"] + to_pixels([centre, [11, W / 2]]).tolist())
    cal = track_video._calibration_from_backend(six)
    out["backend_path_6_points_exact"] = errors(ViewTransformer(cal["pixel_vertices"], cal["court_width"], cal["court_length"]))
    half = dict(page, pitch_points=[[0, 0], [52.5, 0], [0, 68], [52.5, 68]],
                image_points=to_pixels([[0, 0], [52.5, 0], [0, 68], [52.5, 68]]).tolist())
    cal = track_video._calibration_from_backend(half)
    out["backend_path_4_points_left_half_only"] = errors(ViewTransformer(cal["pixel_vertices"], cal["court_width"], cal["court_length"]))
    return out


def movement_test():
    import track_video
    from speed_and_distance_estimator import SpeedAndDistance_Estimator
    from view_transformer import ViewTransformer
    n = 150
    vt = ViewTransformer(PIXEL_CORNERS[[3, 0, 1, 2]], W, L)
    speeds = {1: 5.0, 2: 7.0, 3: 12.0, 4: 0.0}
    tracks = {"players": [], "referees": [{} for _ in range(n)], "ball": [{} for _ in range(n)]}
    for f in range(n):
        frame = {}
        for pid, v in speeds.items():
            xy = np.array([10 + v * f / FPS, 10 + 10 * pid])
            frame[pid] = dict(bbox=[0, 0, 1, 1], team=1 + pid % 2, position_adjusted=tuple(to_pixels([xy])[0]))
        frame[5] = dict(bbox=[0, 0, 1, 1], team=1, position_adjusted=(5.0, 5.0))  # outside the calibrated quad
        tracks["players"].append(frame)
    vt.add_transformed_position_to_tracks(tracks)
    SpeedAndDistance_Estimator(frame_rate=FPS).add_speed_and_distance_to_tracks(tracks)
    summary = track_video._build_summary(tracks, np.zeros(n, int), n, has_movement_data=True, view_transformer=vt, fps=FPS)
    expected = {str(k): dict(speed_kmh=v * 3.6, distance_m=v * (n - 1) / FPS) for k, v in speeds.items()}
    return dict(frames=n, expected=expected, reported=summary["players"],
                note="player 3 exceeds the 40 km/h cap, player 5 is outside the calibrated quad",
                has_movement_data=summary["has_movement_data"])


if __name__ == "__main__":
    report = dict(scope="Synthetic inputs with known ground truth. Not football footage and not accuracy.",
                  tracker_identity=tracker_identity_test(), camera=camera_test(), projection=projection_test(),
                  movement=movement_test())
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))
