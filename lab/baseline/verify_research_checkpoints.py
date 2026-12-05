"""Verify the nine research jersey checkpoints: hash against the published summary, strict load, finite weights, forward shape."""
import hashlib
import json
import sys
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[2]
STUDIES = {"whole_number": ("jersey-lomo-001", 100), "digit_head": ("jersey-digit-001", 20),
           "colour_augmented_digit_head": ("jersey-colour-001", 20)}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(output):
    rows = []
    for recipe, (study, width) in STUDIES.items():
        summary_path = ROOT / "results" / study / "summary.json"
        published = json.loads(summary_path.read_text())["folds"] if summary_path.exists() else {}
        for fold in ("4", "6", "9"):
            path = ROOT / "runs" / study / "run" / f"fold-{fold}" / "weights-epoch-15.pt"
            row = dict(recipe=recipe, held_out_match=fold, file=str(path.relative_to(ROOT)), exists=path.is_file())
            if path.is_file():
                row["sha256"] = sha(path)
                row["published_sha256"] = published.get(fold, {}).get("weights_epoch15_sha256")
                row["hash_matches_published"] = (row["sha256"] == row["published_sha256"]) if row["published_sha256"] else None
                state = torch.load(path, map_location="cpu", weights_only=True)
                model = torchvision.models.efficientnet_b0(weights=None)
                model.classifier = torch.nn.Sequential(torch.nn.Dropout(.4), torch.nn.Linear(1280, width))
                model.load_state_dict(state, strict=True)
                model.eval()
                with torch.inference_mode():
                    out = model(torch.randn(2, 3, 256, 128))
                row.update(plain_state_dict=all(isinstance(v, torch.Tensor) for v in state.values()), tensors=len(state),
                           all_finite=all(bool(torch.isfinite(v.float()).all()) for v in state.values()),
                           output_width=int(out.shape[1]), expected_width=width,
                           parameters=sum(p.numel() for p in model.parameters()), size_mb=round(path.stat().st_size / 2**20, 2))
            rows.append(row)
    ok = all(r["exists"] and r.get("all_finite") and r.get("output_width") == r.get("expected_width") and r.get("hash_matches_published") is not False
             for r in rows)
    report = dict(checkpoints=rows, all_nine_verified=ok and len(rows) == 9, published_hash_available=sum(r.get("published_sha256") is not None for r in rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "checkpoints"}))
    for r in rows:
        print({k: r.get(k) for k in ("recipe", "held_out_match", "exists", "hash_matches_published", "plain_state_dict", "all_finite", "output_width", "parameters", "size_mb")})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
