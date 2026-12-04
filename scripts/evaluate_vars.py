"""Evaluate SoccerNet's frozen VARS model on the accepted binary validation cohort."""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


UPSTREAM = "502fb44a76c254e332394f095d54abc830131a44"
WEIGHTS = "deee5d350d899897545e229aeeadbc893a441bf4b5fc91420d2be69a20e09b32"
REFERENCE = "c7775f97cbdc3001b171361f1316036bf40d61c6aa0e511de61a8a99cecdaf2f"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index_rows(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        incident = row["incident"]
        if incident in result or not re.fullmatch(r"valid/action_[0-9]+", incident):
            raise ValueError(f"Invalid or duplicate incident {incident}")
        result[incident] = row
    return result


def pair_rows(reference: list[dict], candidate: list[dict]) -> list[dict]:
    left, right = index_rows(reference), index_rows(candidate)
    if left.keys() != right.keys():
        raise ValueError("VARS and V7c incident ID sets differ")
    paired = []
    for key, v7c in left.items():
        other = right[key]
        if int(v7c["label"]) != int(other["label"]):
            raise ValueError(f"Label mismatch at {key}")
        item = {"incident": key, "label": int(v7c["label"])}
        for model, row in (("v7c", v7c), ("vars", other)):
            if row["status"] != "ok":
                raise ValueError(f"{model} has incomplete coverage at {key}")
            score = float(row["p_foul"])
            if not 0 <= score <= 1 or int(row["decision"]) != int(score >= 0.5):
                raise ValueError(f"Invalid {model} probability or decision at {key}")
            item[f"{model}_p_foul"] = score
            item[f"{model}_decision"] = int(row["decision"])
        paired.append(item)
    return paired


def resolve_views(valid: Path, row: dict, ann: dict) -> list[Path]:
    binary = {"No offence": 0, "Offence": 1, "Between": 1}
    if binary.get(ann["Offence"].strip()) != int(row["label"]):
        raise ValueError("Raw offence label differs from reference mapping")
    names = [Path(clip["Url"]).stem for clip in ann["Clips"]]
    count = int(row["views"])
    if sorted(names) != [f"clip_{i}" for i in range(count)]:
        raise ValueError("Annotation view IDs differ from reference")
    folder = valid / row["incident"].split("/")[1]
    paths = [folder / f"{name}.mp4" for name in sorted(names)]
    if set(paths) != set(folder.glob("clip_*.mp4")):
        raise ValueError("Video view IDs differ from annotation")
    return paths


def load_official(upstream: Path, weights: Path, device: str):
    import torch
    import torchvision
    from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights

    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                       text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain",
                                     "--", "VARS model"], text=True)
    if revision != UPSTREAM or dirty.strip():
        raise ValueError("Use a clean checkout of the pinned SoccerNet revision")
    if sha256(weights) != WEIGHTS:
        raise ValueError("Unexpected VARS checkpoint digest")
    if torch.__version__.split("+")[0] != "2.7.0" or torchvision.__version__.split("+")[0] != "0.22.0":
        raise ValueError("Use torch 2.7.0 and torchvision 0.22.0 for this protocol")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str((upstream / "VARS model").resolve()))
    import model as official
    from dataset import MultiViewDataset

    # The strict state dict supplies every trained parameter and running buffer.
    # Avoid a second pretrained-backbone download during initialization.
    with patch.object(official, "mvit_v2_s", lambda **kwargs: mvit_v2_s(weights=None)):
        network = official.MVNetwork(net_name="mvit_v2_s", agr_type="attention")
    saved = torch.load(weights, weights_only=True, map_location="cpu")
    network.load_state_dict(saved["state_dict"], strict=True)
    network.eval().to(device)
    transform = MViT_V2_S_Weights.KINETICS400_V1.transforms()

    @torch.inference_mode()
    def score(paths: list[Path]) -> float:
        # Drive upstream's validation-time decoder on our explicit incident list.
        # Its constructor filters labels for the original four-class task.
        sample = SimpleNamespace(clips=[[str(p) for p in paths]], split="Chall",
                                 start=63, end=87, factor=(87-63)/(((87-63)/25)*17),
                                 num_views=5, transform=None, transform_model=transform)
        _, _, video, _ = MultiViewDataset.__getitem__(sample, 0)
        logits, _, _ = network(video.unsqueeze(0).to(device))
        if logits.shape != (4,) or not torch.isfinite(logits).all():
            raise ValueError("Invalid offence/severity logits")
        return float(logits.double().softmax(0)[1:].sum().item())

    return score


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smoke(score) -> None:
    import av
    import numpy as np

    with TemporaryDirectory() as directory:
        paths = [Path(directory) / f"view_{v}.mp4" for v in (0, 1)]
        for v, path in enumerate(paths):
            with av.open(str(path), mode="w") as container:
                stream = container.add_stream("mpeg4", rate=25)
                stream.width = 96
                stream.height = 64
                stream.pix_fmt = "yuv420p"
                for n in range(88):
                    pixels = np.full((64, 96, 3), (n*2+v*32) % 256, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    container.mux(stream.encode(frame))
                container.mux(stream.encode())
        if not math.isfinite(score(paths)):
            raise RuntimeError("Non-finite smoke output")
    print("Official VARS checkpoint loaded strictly; two synthetic videos decoded and scored.")


def compare(pairs: list[dict]) -> dict:
    if __package__:
        from .replay_validation import metrics
    else:
        from replay_validation import metrics

    reports = {}
    for model in ("vars", "v7c"):
        reports[model] = metrics([{"label": r["label"], "decision": r[f"{model}_decision"],
                                   "p_foul": r[f"{model}_p_foul"]} for r in pairs])
    delta = {m: reports["v7c"][m] - reports["vars"][m]
             for m in ("balanced_accuracy", "macro_f1", "roc_auc")}
    for m in ("recall", "f1", "average_precision"):
        delta["no_foul_" + m] = (reports["v7c"]["per_class"]["no_foul"][m] -
                                  reports["vars"]["per_class"]["no_foul"][m])
    wins = {model: sum(r[f"{model}_decision"] == r["label"] and
                       r["v7c_decision"] != r["vars_decision"] for r in pairs)
            for model in reports}
    return {"cohort_size": len(pairs), "metrics": reports, "v7c_minus_vars": delta,
            "unique_correct_decisions": wins}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--valid", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--release", help="Authorized dataset version/revision")
    args = parser.parse_args()
    if not args.smoke and not all((args.valid, args.reference, args.output, args.release)):
        parser.error("Scoring requires --valid, --reference, --release and --output")
    import av
    import torch
    import torchvision
    torch.set_num_threads(2)
    if args.smoke:
        smoke(load_official(args.upstream, args.weights, args.device))
        return
    if sha256(args.reference) != REFERENCE:
        raise ValueError("Provide the exact validation-replay-001 incident CSV")
    with args.reference.open(newline="", encoding="utf8") as f:
        reference = list(csv.DictReader(f))
    expected = set(index_rows(reference))
    annotations = args.valid / "annotations.json"
    actions = json.loads(annotations.read_text(encoding="utf8"))["Actions"]
    if len(expected) != 411 or expected != {f"valid/action_{k}" for k in actions}:
        raise ValueError("Authorized validation annotation IDs differ from the 411 reference IDs")
    score = load_official(args.upstream, args.weights, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, clip_hashes = [], {}
    for ref in reference:
        incident = ref["incident"]
        row = dict(incident=incident, label=ref["label"], views=ref["views"], status="failed",
                   p_foul="", decision="", error="")
        try:
            paths = resolve_views(args.valid, ref, actions[incident.split("action_")[1]])
            for path in paths:
                clip_hashes[f"{incident}/{path.name}"] = sha256(path)
            prob = score(paths)
            row.update(status="ok", p_foul=prob, decision=int(prob >= 0.5))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    write_table(args.output / "vars_incidents.csv", rows)
    completed = sum(row["status"] == "ok" for row in rows)
    info = dict(run_id=args.output.name, release=args.release, split="validation", expected=411,
                scored=completed, upstream=UPSTREAM, checkpoint_sha256=WEIGHTS, reference_sha256=REFERENCE,
                annotations_sha256=sha256(annotations), video_sha256=clip_hashes, threshold=0.5,
                torch=torch.__version__, torchvision=torchvision.__version__, av=av.__version__,
                python=sys.version, device=args.device, platform=platform.platform(),
                script_sha256=sha256(Path(__file__)))
    (args.output / "provenance.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    pairs = pair_rows(reference, rows)
    write_table(args.output / "paired.csv", pairs)
    (args.output / "comparison.json").write_text(json.dumps(compare(pairs), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
