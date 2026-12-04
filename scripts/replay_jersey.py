"""Evaluate the recovered frozen classifier on the original jersey train holdout."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import time
from zipfile import ZipFile


ZIP_HASH = "3af2f15150bac924e9c40d2d01c864ee95da581b1ff13beb3ac38dd6d67972f1"
CKPT_HASH = "7a65410ac141ba47e0027c9d8a81f3c069140d34d6007a36c43bbb0522999f3d"
THRESHOLDS = (0., .2, .3, .4, .5, .6, .7)
BUDGETS = (1, 5, 10, 25, 50, 100)


def split_ids(gt: dict[str, int]) -> list[str]:
    known = sorted((key for key in gt if gt[key] != -1), key=int)
    random.Random(42).shuffle(known)
    return known[:int(len(known)*0.15)]


def budget_frames(frames: list[str], budget: int) -> list[str]:
    """Offline rank-uniform sampling in numeric frame order, midpoint for one crop."""
    if not frames or budget < 1:
        raise ValueError("Empty tracklet or invalid frame budget")
    frames = sorted(frames, key=lambda name: int(Path(name).stem.rsplit("_", 1)[1]))
    n = len(frames)
    if budget == 1:
        return [frames[(n-1)//2]]
    if budget >= n:
        return frames
    return [frames[i*(n-1)//(budget-1)] for i in range(budget)]


def plurality(predictions: list[tuple[int, float]], cutoff: float) -> tuple[int, int]:
    votes = Counter(p for p, conf in predictions if conf >= cutoff)
    return (votes.most_common(1)[0][0] if votes else -1, sum(votes.values()))


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


FRAME_FIELDS = ("archive_member", "label", "argmax", "max_softmax")


def recover_prefix(path: Path, fingerprint: str, ordered: list[str],
                   labels: dict[str, int], classes: int) -> dict[str, tuple[int, float]]:
    """Verify a private interrupted run before carrying its scored rows forward."""
    if sha(path) != fingerprint:
        raise ValueError("Interrupted frame file differs from its expected digest")
    scores = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FRAME_FIELDS):
            raise ValueError("Unexpected frame CSV header")
        for i, row in enumerate(reader):
            name = row["archive_member"]
            if i >= len(ordered) or name != ordered[i] or name in scores:
                raise ValueError(f"Frame {i+1} is outside the expected ordered prefix")
            if int(row["label"]) != labels[name.split("/")[2]]:
                raise ValueError(f"Label mismatch for {name}")
            pred, confidence = int(row["argmax"]), float(row["max_softmax"])
            if not 0 <= pred < classes or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid cached score for {name}")
            scores[name] = pred, confidence
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("new_run", type=Path)
    parser.add_argument("--full", action="store_true", help="Score every crop and all frame budgets")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume-prefix", type=Path, help="Frame CSV from the interrupted full run")
    parser.add_argument("--prefix-sha256", help="Verified SHA-256 of the interrupted frame CSV")
    args = parser.parse_args()
    if bool(args.resume_prefix) != bool(args.prefix_sha256) or (args.resume_prefix and not args.full):
        parser.error("Resuming requires --full, --resume-prefix and --prefix-sha256 together")
    if sha(args.zip) != ZIP_HASH or sha(args.checkpoint) != CKPT_HASH:
        raise ValueError("Input SHA-256 differs from the audited dataset or checkpoint")

    import PIL
    from PIL import Image
    import torch
    import torchvision
    from torchvision import models, transforms

    torch.set_num_threads(args.threads)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = models.efficientnet_b0(weights=None)
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(1280, ck["num_classes"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device=args.device, memory_format=torch.channels_last).eval()
    tfm = transforms.Compose([transforms.Resize(ck["input_size"]), transforms.ToTensor(),
                              transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    args.new_run.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.zip) as z:
        gt = json.loads(z.read("train/train_gt.json"))
        val = split_ids(gt)
        members = defaultdict(list)
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) == 4 and parts[:2] == ["train", "images"] and name.endswith(".jpg"):
                members[parts[2]].append(name)
        budgets = list(BUDGETS) if args.full else [1,5]
        policies = [str(b) for b in budgets] + (["full"] if args.full else [])
        crops = {}
        for pid in val:
            crops[pid] = {str(b): budget_frames(members[pid], b) for b in budgets}
            if args.full:
                # The original script sorts JPEG filenames lexically, affecting tie resolution.
                crops[pid]["full"] = sorted(members[pid])
        ordered = list(dict.fromkeys(name for pid in val for names in crops[pid].values() for name in names))
        scores = (recover_prefix(args.resume_prefix, args.prefix_sha256, ordered, gt, ck["num_classes"])
                  if args.resume_prefix else {})
        reused = len(scores)
        start = time.perf_counter()
        with torch.inference_mode(), (args.new_run/"frames.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FRAME_FIELDS)
            for name, (pred, conf) in scores.items():
                writer.writerow([name, gt[name.split("/")[2]], pred, conf])
            for i in range(0, len(ordered), 64):
                names = ordered[max(i, reused):i+64]
                if not names:
                    continue
                images = []
                for name in names:
                    with Image.open(io.BytesIO(z.read(name))) as img:
                        images.append(tfm(img.convert("RGB")))
                batch = torch.stack(images).to(device=args.device, memory_format=torch.channels_last)
                confidence, predicted = model(batch).softmax(1).max(1)
                for name, pred, conf in zip(names, predicted.tolist(), confidence.tolist()):
                    scores[name] = (pred, conf)
                    writer.writerow([name, gt[name.split("/")[2]], pred, conf])
        elapsed = time.perf_counter() - start
    rows = []
    for policy in policies:
        for thr in THRESHOLDS:
            totals = Counter()
            for pid in val:
                predictions = [scores[name] for name in crops[pid][policy]]
                voted, votes = plurality(predictions, thr)
                totals.update(correct=int(voted == gt[pid]), accepted=int(voted != -1), votes=votes,
                              frames=len(predictions), frame_correct=sum(p == gt[pid] for p, _ in predictions))
            rows.append(dict(budget=policy, threshold=thr, **totals, tracklets=len(val)))
    result = dict(dataset_revision="c33a74e58d41d9fc931810cd40aecd4adea822d6", zip_sha256=ZIP_HASH,
                  checkpoint_sha256=CKPT_HASH, checkpoint_epoch=ck["epoch"], checkpoint_val_acc=ck["val_acc"],
                  private_frame_csv_sha256=sha(args.new_run/"frames.csv"), code_sha256=sha(Path(__file__)),
                  train_gt_rows=len(gt), excluded_unreadable=sum(n==-1 for n in gt.values()),
                  known_training_rows=len(gt)-sum(n==-1 for n in gt.values())-len(val),
                  validation_tracklets=len(val), available_validation_frames=sum(len(members[p]) for p in val),
                  unique_evaluated_frames=len(scores), validation_ids_sha256=hashlib.sha256("\n".join(val).encode()).hexdigest(),
                  resumed_prefix_sha256=args.prefix_sha256, reused_frame_scores=reused,
                  newly_scored_frames=len(scores)-reused, current_frame_loop_seconds=elapsed,
                  batch_size=64, device=args.device, threads=args.threads,
                  input_memory_format="channels_last", inference_dtype="float32",
                  processor=platform.processor(), python=platform.python_version(), torch=torch.__version__,
                  torchvision=torchvision.__version__, pillow=PIL.__version__, results=rows)
    (args.new_run/"summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(f"{len(scores)} unique crops in {elapsed:.1f}s; {len(val)} tracklets")


if __name__ == "__main__":
    main()
