"""Frozen V7c inference on operator-selected incident windows. No downloads or training."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FRAMES, SIZE, MAX_WINDOW = 16, 224, 900
THRESHOLD = 0.5
BACKBONE = "r2plus1d_18-91a641e6.pth"
BACKBONE_SHA256 = "91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8"


@lru_cache(maxsize=1)
def reference():
    """Reuse the immutable replay's audited loader without importing the upstream application's scripts."""
    spec = importlib.util.spec_from_file_location("v7c_reference", ROOT / "scripts/replay_validation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locations():
    import torch
    original = os.environ.get("FOULPRAISAL_ORIGINAL_AI")
    return Path(original) if original else None, Path(torch.hub.get_dir()) / "checkpoints" / BACKBONE


def inventory():
    records = json.loads((ROOT / "docs/recovery.json").read_text(encoding="utf-8"))
    return {r["path"]: r["sha256"] for r in records["files"]}


def availability():
    """Surface configuration problems without exposing private filesystem paths."""
    issues = []
    try:
        root, weights = locations()
        replay = reference()
        if root is None:
            issues.append("Set FOULPRAISAL_ORIGINAL_AI to the original ai folder and restart the Lab.")
        else:
            source = root / "foul/src/model_v7.py"
            if not source.is_file() or hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != replay.MODEL_HASH:
                issues.append("The audited V7c model source is missing or changed.")
            expected = inventory()
            for seed in replay.SEEDS:
                key = f"using_models/foul/ensemble/seed_{seed}_best.pt"
                if not (root / key).is_file() or replay.digest(root / key) != expected[key]:
                    issues.append(f"The verified V7c checkpoint for seed {seed} is missing or changed.")
        if not weights.is_file():
            issues.append(f"Place {BACKBONE} in the Torch Hub checkpoints cache. See the Lab setup guide.")
        elif backbone_hash(weights) != BACKBONE_SHA256:
            issues.append("The cached R(2+1)D-18 backbone failed verification.")
    except (ImportError, KeyError, OSError, ValueError):
        issues.append("Cannot read the V7c inference environment or recovery inventory.")
    return dict(available=not issues, issues=issues, threshold=THRESHOLD, min_frames=FRAMES, max_frames=MAX_WINDOW)


def backbone_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def sample_indices(start, end):
    """Inclusive, zero-based bounds. Match the archived extractor's rounding within the window."""
    if start < 0 or not FRAMES <= end - start + 1 <= MAX_WINDOW:
        raise ValueError(f"Select {FRAMES} to {MAX_WINDOW} consecutive frames per view.")
    return (start + np.rint(np.linspace(0, end - start, FRAMES)).astype(int)).tolist()


def sample(path, indices, check):
    """Keep only the sampled frames. Never silently substitute the last good frame on decode failure."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened() or (indices[0] and not cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])):
            raise ValueError("Cannot open this view at the selected frame.")
        for i in range(indices[0], indices[-1] + 1):
            check()
            if not cap.grab():
                raise ValueError(f"Cannot decode frame {i}. Check the view or choose a shorter window.")
            if i == indices[len(frames)]:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read sample at frame {i}.")
                frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR))
    finally:
        cap.release()
    return np.stack(frames)


def clip_tensor(rgb):
    import torch
    # The archived V7 extractor uses these channel statistics, not torchvision's preset transform.
    x = torch.from_numpy(rgb).permute(3, 0, 1, 2).float() / 255.0
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


def score(features, heads):
    """Mean of four sigmoid scores. Cast all inputs before padding, even with four actual views."""
    import torch
    seeds = reference().SEEDS
    if len(heads) != len(seeds) or not 1 <= len(features) <= 4:
        raise ValueError("V7c requires all four heads and one to four views.")
    if any(f.shape != (512,) or not f.is_floating_point() or not f.isfinite().all() for f in features):
        raise ValueError("Invalid video features. No decision was made.")
    batch = torch.zeros(1, 4, 512, dtype=torch.float32)
    batch[0, :len(features)] = torch.stack(features).float().cpu()
    mask = (torch.arange(4) < len(features))[None]
    scores = []
    for seed, head in zip(seeds, heads):
        logit = head(batch, mask)
        if not math.isfinite(logit.item()):
            raise ValueError("Invalid V7c output. No decision was made.")
        scores.append(dict(seed=seed, score=logit.sigmoid().item()))
    mean = sum(h["score"] for h in scores) / len(scores)
    return dict(heads=scores, foul_score=mean, threshold=THRESHOLD, label="foul" if mean >= THRESHOLD else "no_foul",
                foul_votes=sum(h["score"] >= THRESHOLD for h in scores))


class V7c:
    def __init__(self, root, weights):
        import torch
        from torchvision.models.video import r2plus1d_18
        if root is None or not weights.is_file() or backbone_hash(weights) != BACKBONE_SHA256:
            raise ValueError("The original V7c files and verified R(2+1)D-18 backbone are required.")
        replay = reference()
        self.heads, hashes = replay.load_heads(root, inventory())
        for head in self.heads:
            head.requires_grad_(False)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        backbone = r2plus1d_18(weights=None)
        backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        backbone.fc = torch.nn.Identity()
        self.backbone = backbone.eval().requires_grad_(False).to(self.device)
        self.provenance = dict(model="V7c", model_source_lf_sha256=replay.MODEL_HASH, checkpoints=hashes,
                               backbone="R(2+1)D-18 Kinetics-400", backbone_sha256=BACKBONE_SHA256,
                               backbone_device=self.device, head_device="cpu", dtype="float32",
                               preprocessing="16 uniform RGB frames, 224x224, V7 channel normalisation")

    def feature(self, rgb):
        return self.backbone(clip_tensor(rgb).to(self.device))[0].float().cpu()
