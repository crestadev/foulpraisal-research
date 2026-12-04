"""Replay the audited V7c heads on the private archive's validation manifest."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 3407, 7)
MODEL_HASH = "70deb783740c506d27594cd02192d82c5f9b6f158424b80125ff8045e455b7ed"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_heads(archive: Path, inventory: dict) -> tuple[list, dict]:
    source = archive / "foul/src/model_v7.py"
    code = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(code).hexdigest() != MODEL_HASH:
        raise ValueError("Archive model differs from the audited source")
    namespace = {"__name__": "recovered_model"}
    exec(compile(code, str(source), "exec"), namespace)
    heads, hashes = [], {}
    for seed in SEEDS:
        name = f"using_models/foul/ensemble/seed_{seed}_best.pt"
        hashes[name] = digest(archive / name)
        if hashes[name] != inventory[name]:
            raise ValueError(f"Unexpected checkpoint at {name}")
        ckpt = torch.load(archive / name, weights_only=True, map_location="cpu")
        if ckpt["config"]["project"]["seed"] != seed:
            raise ValueError(f"Seed mismatch in {name}")
        cfg = SimpleNamespace(model=SimpleNamespace(**ckpt["config"]["model"]))
        head = namespace["build_model_v7"](cfg)
        head.load_state_dict(ckpt["model_state_dict"], strict=True)
        heads.append(head.eval())
    return heads, hashes


def metrics(rows: list[dict]) -> dict:
    positives = [r["p_foul"] for r in rows if r["label"] == 1]
    negatives = [r["p_foul"] for r in rows if r["label"] == 0]
    if not positives or not negatives:
        raise ValueError("Both classes are required")
    cm = [[sum(r["label"] == i and r["decision"] == j for r in rows)
           for j in range(2)] for i in range(2)]
    classes = {}
    for i, name in enumerate(("no_foul", "foul")):
        tp = cm[i][i]
        actual = sum(cm[i])
        predicted = cm[0][i] + cm[1][i]
        classes[name] = dict(support=actual, precision=tp/predicted if predicted else None,
                             recall=tp/actual, f1=2*tp/(actual+predicted))
        score_groups = defaultdict(list)
        for row in rows:
            score = row["p_foul"] if i == 1 else 1 - row["p_foul"]
            score_groups[score].append(row["label"] == i)
        hits = seen = 0
        average_precision = 0.0
        for score in sorted(score_groups, reverse=True):
            group = score_groups[score]
            hits += sum(group)
            seen += len(group)
            average_precision += (sum(group)/actual) * (hits/seen)
        classes[name]["average_precision"] = average_precision
    auc = sum((p > n) + 0.5*(p == n) for p in positives for n in negatives)
    return dict(confusion_matrix=cm, per_class=classes,
                balanced_accuracy=sum(c["recall"] for c in classes.values())/2,
                macro_f1=sum(c["f1"] for c in classes.values())/2,
                roc_auc=auc/(len(positives)*len(negatives)))


def score_views(features: list[torch.Tensor], heads: list) -> tuple[str, list[float]]:
    """Retain the legacy dtype diagnostic and normalize every scored input."""
    if not 1 <= len(features) <= 4:
        raise ValueError("Expected one to four real camera views")
    mask = (torch.arange(4) < len(features))[None]
    padding = [torch.zeros_like(features[0], dtype=torch.float32)
               for _ in range(4 - len(features))]
    batch = torch.stack([*features, *padding])[None]
    try:
        heads[0](batch, mask)
        legacy_status = "ok"
    except RuntimeError as exc:
        legacy_status = str(exc)
    batch = batch.float()
    return legacy_status, [head(batch, mask).sigmoid().item() for head in heads]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New directory for this replay")
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    inventory = {r["path"]: r["sha256"] for r in
                 json.loads((ROOT/"docs/recovery.json").read_text())["files"]}
    heads, hashes = load_heads(args.archive, inventory)
    manifest = "foul/outputs/manifests/valid_manifest.json"
    manifest_path = args.archive / manifest
    if digest(manifest_path) != inventory[manifest]:
        raise ValueError("Validation manifest differs from the recovery inventory")
    groups = defaultdict(list)
    for clip in json.loads(manifest_path.read_text())["clips"]:
        groups[clip["action_id"]].append(clip)
    args.output.mkdir(parents=True, exist_ok=False)
    feature_hashes, rows = {}, []
    fields = ["incident", "label", "views", "legacy_status", "status", "error",
              *(f"p_seed_{s}" for s in SEEDS), "p_foul", "decision"]
    for action in sorted(groups, key=int):
        clips = sorted(groups[action], key=lambda c: c["clip"])
        row = dict(incident=f"valid/action_{action}", views=len(clips), status="failed")
        try:
            labels = {c["label"] for c in clips}
            if len(labels) != 1 or not labels <= {0, 1}:
                raise ValueError("Contradictory or invalid labels")
            row["label"] = labels.pop()
            if len(clips) > 4 or len({c["clip"] for c in clips}) != len(clips):
                raise ValueError("Unexpected view count or duplicate clip")
            features = []
            for c in clips:
                key = f"{row['incident']}/{c['clip']}.pt"
                path = args.archive / "foul/outputs_v7/features" / key
                feature_hashes[key] = digest(path)
                x = torch.load(path, weights_only=True, map_location="cpu").squeeze()
                if x.shape != (512,) or not x.is_floating_point() or not x.isfinite().all():
                    raise ValueError(f"Invalid feature {key}")
                features.append(x)
            row["legacy_status"], scores = score_views(features, heads)
            if not all(math.isfinite(s) for s in scores):
                raise ValueError("Non-finite head output")
            row.update({f"p_seed_{s}": p for s, p in zip(SEEDS, scores)})
            row["p_foul"] = sum(scores)/len(scores)
            row.update(decision=int(row["p_foul"] >= 0.5), status="ok")
        except (OSError, ValueError, RuntimeError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    with (args.output/"incidents.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    good = [r for r in rows if r["status"] == "ok"]
    record = dict(run_id=args.output.name, scope="manifest-based validation reconstruction",
                  device="cpu", platform=platform.platform(), cpu=platform.processor(),
                  python=sys.version, torch=torch.__version__, threads=1,
                  threshold=0.5, seeds=SEEDS, model_source_lf_sha256=MODEL_HASH,
                  replay_script_sha256=digest(Path(__file__)), checkpoints=hashes,
                  manifest_sha256=inventory[manifest], expected=len(groups), scored=len(good),
                  legacy_failures=sum(r.get("legacy_status", "ok") != "ok" for r in rows),
                  metrics=metrics(good) if len({r["label"] for r in good})==2 else None,
                  wall_seconds=time.perf_counter()-start)
    for name, obj in [("summary",record), ("feature_hashes",feature_hashes)]:
        (args.output/f"{name}.json").write_text(json.dumps(obj, indent=2)+"\n", encoding="utf8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
