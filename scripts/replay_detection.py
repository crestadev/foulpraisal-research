"""Audit the private Roboflow splits and evaluate the recovered four-class detector."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import shutil
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


NAMES = ["ball", "goalkeeper", "player", "referee"]
BEST = "31754d7dcf84bdf3ad2717e9756bb2d4545df48daaa2592f18db3737b8c61879"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root: Path) -> dict:
    splits, groups = {}, {}
    for split in ("train", "valid", "test"):
        folder = root / split
        images = sorted((folder/"images").glob("*.jpg"))
        labels = {p.stem: p for p in (folder/"labels").glob("*.txt")}
        if not images or {p.stem for p in images} != labels.keys():
            raise ValueError(f"Image and annotation keys do not match in {split}")
        signature = hashlib.sha256()
        classes = Counter()
        keys = {"image_sha256": set(), "pre_export_stem": set(), "filename_prefix": set()}
        for im in images:
            annotation = labels[im.stem]
            h = sha(im)
            stem = im.stem.split(".rf.")[0]
            keys["image_sha256"].add(h)
            keys["pre_export_stem"].add(stem)
            keys["filename_prefix"].add(stem.split("_")[0])
            signature.update(f"{im.name}\t{h}\t{sha(annotation)}\n".encode())
            for line in annotation.read_text().splitlines():
                c, *coords = line.split()
                if int(c) not in range(len(NAMES)) or len(coords) != 4:
                    raise ValueError(f"Unexpected YOLO annotation in {annotation.name}")
                classes[NAMES[int(c)]] += 1
        splits[split] = {"images": len(images), "boxes": dict(classes),
                         "content_sha256": signature.hexdigest(),
                         "distinct": {k: len(v) for k,v in keys.items()}}
        groups[split] = keys
    overlaps = {}
    for a, b in itertools.combinations(groups, 2):
        overlaps[f"{a}/{b}"] = {k: len(v & groups[b][k]) for k,v in groups[a].items()}
    return {"splits": splits, "pairwise_intersections": overlaps}


def size_recall(predictions, directory: Path, cutoff: float = .25) -> dict:
    """Confidence-ordered one-to-one same-class IoU50 matches, stratified by GT area."""
    import numpy as np
    from PIL import Image

    counts = {name: {size: [0, 0] for size in ("small", "larger")} for name in NAMES}
    for path, boxes in predictions:
        with Image.open(path) as im:
            w, h = im.size
        targets = []
        for line in (directory/"labels"/(path.stem + ".txt")).read_text().splitlines():
            cls, x, y, bw, bh = map(float, line.split())
            bounds = np.array([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
            size = "small" if bw*w*bh*h < 32**2 else "larger"
            targets.append((int(cls), bounds, size))
            counts[NAMES[int(cls)]][size][1] += 1
        matched = set()
        for x1,y1,x2,y2,conf,cls in sorted(boxes, key=lambda b: -b[4]):
            if conf < cutoff:
                continue
            best, best_iou = None, 0.0
            for j, (label, b, _) in enumerate(targets):
                if label != cls or j in matched:
                    continue
                inter = max(0, min(x2,b[2])-max(x1,b[0])) * max(0,min(y2,b[3])-max(y1,b[1]))
                union = (x2-x1)*(y2-y1) + (b[2]-b[0])*(b[3]-b[1]) - inter
                overlap = inter / union if union > 0 else 0.
                if overlap > best_iou:
                    best, best_iou = j, overlap
            if best is not None and best_iou >= .5:
                matched.add(best)
                label, _, size = targets[best]
                counts[NAMES[label]][size][0] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("new_run", type=Path)
    args = parser.parse_args()
    run = args.new_run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run/"settings").mkdir()
    os.environ.update(YOLO_CONFIG_DIR=str(run/"settings"), YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    import torch
    import torchvision
    import ultralytics
    import yaml
    from ultralytics import YOLO

    weights = args.archive / "using_models/yolo_detection/best.pt"
    if sha(weights) != BEST or ultralytics.__version__ != "8.4.12":
        raise ValueError("Expected the audited checkpoint and Ultralytics 8.4.12")
    root = args.archive / "YOLO26/training/football-players-detection-1/football-players-detection-1"
    audit = inventory(root)
    torch.set_num_threads(4)
    detector = YOLO(weights)
    if detector.names != dict(enumerate(NAMES)):
        raise ValueError("Checkpoint class order differs from dataset")
    with TemporaryDirectory(dir=run) as temp:
        # Ultralytics writes label caches next to input directories. Keep archive read-only.
        data = Path(temp)
        for sub in ("images", "labels"):
            shutil.copytree(root/"valid"/sub, data/"valid"/sub)
        cfg = data/"data.yaml"
        cfg.write_text(yaml.safe_dump(dict(path=str(data), train="valid/images",
                                           val="valid/images", names=NAMES)))
        start = time.perf_counter()
        metrics = detector.val(data=str(cfg), split="val", device="cpu", batch=32, workers=0,
                               imgsz=640, conf=.001, iou=.7, half=False, plots=False,
                               save_json=False, project=str(run), name="evaluation")
        seconds = time.perf_counter()-start
        outputs = detector.predict(str(data/"valid/images"), imgsz=640, conf=.25, iou=.7,
                                   device="cpu", rect=False, batch=1, verbose=False, save=False,
                                   project=str(run), name="size-review", stream=True)
        by_image = [(Path(r.path), r.boxes.data.cpu().numpy()) for r in outputs]
        if len({p.name for p,_ in by_image}) != audit["splits"]["valid"]["images"]:
            raise ValueError("Incomplete predictions for size analysis")
        size_counts = size_recall(by_image, data/"valid")
    keys = ["precision", "recall", "mAP50", "mAP50_95"]
    scores = {NAMES[int(cls)]: dict(zip(keys, map(float, metrics.class_result(i))))
              for i,cls in enumerate(metrics.ap_class_index)}
    report = {"run": run.name, "weights_sha256": BEST, "dataset": audit,
              "versions": {"torch":torch.__version__, "torchvision":torchvision.__version__,
                           "ultralytics":ultralytics.__version__, "python":platform.python_version()},
              "evaluation": {"device":"cpu", "processor":platform.processor(),"threads_requested":4,
                             "split":"valid","imgsz":640,"batch":32,"conf":.001,"iou":.7},
              "overall": dict(zip(keys, map(float, metrics.mean_results()))), "by_class": scores,
              "cpu_ms_per_image": metrics.speed, "validation_wall_seconds": seconds,
              "size_recall_hits_and_support_at_conf25_iou50": size_counts}
    (run/"aggregate.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
