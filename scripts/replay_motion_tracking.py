"""Run the upstream ByteTrack motion-only control on fingerprinted SoccerNet boxes."""

import argparse
import configparser
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "results/tracking-audit-001/sequence-audit.csv"
REVISION = "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"
PARAMETERS = dict(track_thresh=.05, track_buffer=180, match_thresh=1.0, mot20=False)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inclusive_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The pixel-inclusive xyxy overlap convention used by ByteTrack's cython_bbox."""
    lo = np.maximum(left[:, None, :2], right[None, :, :2])
    hi = np.minimum(left[:, None, 2:], right[None, :, 2:])
    inter = np.maximum(0, hi-lo+1).prod(axis=2)
    left_area = (left[:, 2:] - left[:, :2] + 1).prod(axis=1)
    right_area = (right[:, 2:] - right[:, :2] + 1).prod(axis=1)
    union = left_area[:, None] + right_area - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def load_tracker(source: Path):
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", source, "status", "--porcelain", "--", "yolox/tracker"], text=True)
    if revision != REVISION or dirty.strip():
        raise ValueError("Use the clean, pinned ByteTrack tracker sources")
    # Import only the tracker package. Its parent also initializes the YOLOX detector.
    package = ModuleType("yolox")
    package.__path__ = [str(source.resolve() / "yolox")]
    overlap = ModuleType("cython_bbox")
    overlap.bbox_overlaps = inclusive_iou
    with patch.dict(sys.modules, {"yolox": package, "cython_bbox": overlap}):
        from yolox.tracker.byte_tracker import BYTETracker, BaseTrack
    return BYTETracker, BaseTrack


def run_sequence(tracker_class, folder: Path, output: Path) -> dict:
    info = configparser.ConfigParser()
    info.read(folder/"seqinfo.ini", encoding="utf-8-sig")
    cfg = info["Sequence"]
    length = cfg.getint("seqLength")
    shape = (cfg.getint("imHeight"), cfg.getint("imWidth"))
    tracker = tracker_class(SimpleNamespace(**PARAMETERS), frame_rate=cfg.getint("frameRate"))
    # Read only frame, left, top, width, height, confidence. IDs and GT never enter update().
    data = np.loadtxt(folder/"det/det.txt", delimiter=",", usecols=(0,2,3,4,5,6), dtype=np.float32, ndmin=2)
    data = data[np.argsort(data[:, 0])]
    frames = data[:, 0].astype(int)
    if (not np.isfinite(data).all() or not np.array_equal(data[:, 0], frames)
            or np.any((frames < 1) | (frames > length)) or np.any(data[:, 3] < 0) or np.any(data[:, 4] <= 0)):
        raise ValueError(f"Invalid MOT input at {folder.name}")
    # SNMOT-065 has a supplied box with width zero and positive height. Its
    # width/height is defined for the upstream Kalman update. Preserve it.
    zero_width = int((data[:, 3] == 0).sum())
    slices = np.searchsorted(frames, np.arange(1, length+2))
    data[:, 3:5] += data[:, 1:3]
    update_seconds = 0.0
    predictions = 0
    with output.open("x", encoding="ascii", newline="") as stream:
        for i in range(length):
            dets = data[slices[i]:slices[i+1], 1:].copy()
            start = time.perf_counter()
            tracks = tracker.update(dets, shape, shape)
            update_seconds += time.perf_counter()-start
            for tr in tracks:
                x, y, w, h = tr.tlwh
                stream.write(f"{i+1},{tr.track_id},{x:.6f},{y:.6f},{w:.6f},{h:.6f},{tr.score:.6f},-1,-1,-1\n")
            predictions += len(tracks)
    return dict(sequence=folder.name, frames=length, detections=len(data), zero_width=zero_width, predictions=predictions,
                update_seconds=update_seconds, predictions_sha256=sha(output),
                seqinfo_sha256=sha(folder/"seqinfo.ini"))


def generate(args, rows):
    tracker_class, base_track = load_tracker(args.bytetrack)
    out = args.run / "motion"
    args.run.mkdir(parents=True, exist_ok=False)
    out.mkdir()
    series = []
    start = time.perf_counter()
    # Upstream uses the removed NumPy alias np.float (Python float).
    with patch.object(np, "float", float, create=True), threadpool_limits(limits=1):
        for row in rows:
            name = row["sequence"]
            folder = args.train / name
            if sha(folder/"det/det.txt") != row["det_sha256"]:
                raise ValueError(f"Unexpected detection file at {name}")
            base_track._count = 0
            series.append(run_sequence(tracker_class, folder, out/f"{name}.txt"))
    meta = dict(run_id=args.run.name, upstream=REVISION, parameters=PARAMETERS, overlap="inclusive xyxy NumPy",
                record_type="given-box, motion-only control", sequence_manifest_sha256=sha(INPUTS),
                driver_sha256=sha(Path(__file__)), sequences=series, python=platform.python_version(),
                versions={k:version(k) for k in ("numpy","scipy","lap","torch","threadpoolctl")},
                processor=platform.processor(), blas_threads=1, generation_seconds=time.perf_counter()-start)
    (args.run/"generation.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


def measurements(record: dict) -> dict:
    hota, identity, clear = record["HOTA"], record["Identity"], record["CLEAR"]
    values = {k: float(np.mean(hota[k]))*100 for k in ("HOTA","DetA","AssA","DetRe","DetPr")}
    values["IDF1"] = 100*float(identity["IDF1"])
    values.update({k:100*float(clear[k]) for k in ("MOTA","MOTP","CLR_Re","CLR_Pr")})
    values.update({k:int(clear[k]) for k in ("IDSW","Frag","MT","PT","ML","CLR_TP","CLR_FP","CLR_FN")})
    return values


def evaluate(args, rows):
    root = args.trackeval.resolve()
    sys.path.insert(0, str(root))
    import trackeval

    generation = json.loads((args.run/"generation.json").read_text(encoding="utf-8"))
    names = [r["sequence"] for r in rows]
    stats = generation["sequences"]
    if ([r["sequence"] for r in stats] != names or generation["sequence_manifest_sha256"] != sha(INPUTS)):
        raise ValueError("Prediction inventory differs from the audit")
    if {p.stem for p in (args.run/"motion").glob("*.txt")} != set(names):
        raise ValueError("Prediction sequence coverage differs from the audit")
    for row, run in zip(rows, stats, strict=True):
        name = row["sequence"]
        if (sha(args.train/name/"gt/gt.txt") != row["gt_sha256"]
                or sha(args.train/name/"seqinfo.ini") != run["seqinfo_sha256"]
                or sha(args.run/"motion"/f"{name}.txt") != run["predictions_sha256"]):
            raise ValueError(f"Evaluation input changed at {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = trackeval.datasets.MotChallenge2DBox(dict(
        GT_FOLDER=str(args.train.resolve()), TRACKERS_FOLDER=str(args.run.resolve()),
        TRACKERS_TO_EVAL=["motion"], SEQ_INFO={r["sequence"]:r["frames"] for r in stats},
        SKIP_SPLIT_FOL=True, TRACKER_SUB_FOLDER="", SPLIT_TO_EVAL="train", DO_PREPROC=False,
        CLASSES_TO_EVAL=["pedestrian"], PRINT_CONFIG=False))
    evaluator = trackeval.Evaluator(dict(
        PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False, OUTPUT_SUMMARY=False,
        OUTPUT_DETAILED=False, PLOT_CURVES=False, LOG_ON_ERROR=None))
    metric_config = {"PRINT_CONFIG":False}
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(metric_config), trackeval.metrics.Identity(metric_config)]
    with threadpool_limits(limits=1):
        results, _ = evaluator.evaluate([dataset], metrics)
    record = results[dataset.get_name()]["motion"]
    per_seq = []
    for name, run in zip(names, stats, strict=True):
        per_seq.append({k:run[k] for k in ("sequence","frames","detections","zero_width","predictions","update_seconds")}
                       | measurements(record[name]["pedestrian"]))
    with (args.output/"per-sequence.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_seq[0]))
        writer.writeheader()
        writer.writerows(per_seq)
    combined = measurements(record["COMBINED_SEQ"]["pedestrian"])
    frames = sum(r["frames"] for r in stats)
    seconds = sum(r["update_seconds"] for r in stats)
    meta = {k:v for k,v in generation.items() if k != "sequences"}
    meta.update(combined=combined, frames=frames, sequences=len(names),
                detections=sum(r["detections"] for r in stats), predictions=sum(r["predictions"] for r in stats),
                zero_width_boxes_retained=sum(r["zero_width"] for r in stats),
                generation_sha256=sha(args.run/"generation.json"), track_update_seconds=seconds,
                track_update_ms_per_frame=1000*seconds/frames, track_update_frames_per_second=frames/seconds,
                do_preproc=False, class_label="pedestrian (all nonzero marked targets)",
                trackeval_source_sha256={p.relative_to(root).as_posix():sha(p)
                                         for p in sorted((root/"trackeval").rglob("*.py"))})
    (args.output/"summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(combined))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    track = commands.add_parser("track", help="Generate private predictions in a new run directory")
    score = commands.add_parser("evaluate", help="Evaluate completed predictions in a new results directory")
    for stage in (track, score):
        stage.add_argument("train", type=Path)
        stage.add_argument("run", type=Path)
    track.add_argument("bytetrack", type=Path)
    score.add_argument("trackeval", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    with INPUTS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    roster = [row["sequence"] for row in rows]
    if len(roster) != 57 or len(set(roster)) != 57:
        raise ValueError("Expected 57 distinct training sequences")
    if args.stage == "track":
        generate(args, rows)
    else:
        evaluate(args, rows)


if __name__ == "__main__":
    main()
