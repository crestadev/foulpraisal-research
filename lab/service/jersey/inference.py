"""Advisory jersey-number recognition over the historical classifier and the research refits.

The research preprocessing (`transforms_for`), number decoder (`to_numbers`), model constructor (`build_model`), registered
rank-uniform sampling (`uniform_indices`) and registered decision rule (`jersey_game8_rules.cutoffs`) are imported in place from
`scripts/`, not reimplemented. Checkpoints are loaded as published, never trained here.

Predictions are advisory. Nothing in this module accepts or returns a tracker, so it cannot overwrite a tracking identity.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
FOLDS = ("4", "6", "9")
HISTORICAL_SHA256 = "7a65410ac141ba47e0027c9d8a81f3c069140d34d6007a36c43bbb0522999f3d"
STUDIES = {"whole_number": ("jersey-lomo-001", "number", 100), "digit_head": ("jersey-digit-001", "digits", 20),
           "colour_augmented_digit_head": ("jersey-colour-001", "digits", 20)}
REGISTERED_LOW, REGISTERED_HIGH = 0.35, 0.60  # jersey_game8_rules.decide("historical"), not chosen here
ARMS = (1, 5, 25)

GENERALIZATION_NOTICE = (
    "Development evidence only. The matches used to evaluate these readers belong to the release the original classifier was fitted on, "
    "and five-frame accuracy was markedly lower when the kit or the number was absent from fitting. No independent validation on newly "
    "authorised matches has been run. Pipeline crops are not the SoccerNet person crops used in research. Treat every prediction as advisory.")


def research():
    """The research modules, imported from their published location."""
    sys.dont_write_bytecode = True
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import jersey_game8_rules, jersey_lomo, train_jersey_lomo
    return jersey_lomo, train_jersey_lomo, jersey_game8_rules


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    recipe: str
    fold: str | None
    path: Path
    expected_sha256: str | None
    head: str
    width: int | None
    fitting_exposure: str
    study: str | None = None

    @property
    def label(self):
        return self.recipe if self.fold is None else f"{self.recipe}/fold-{self.fold}"


def _published(study, fold):
    summary = ROOT / "results" / study / "summary.json"
    return json.loads(summary.read_text())["folds"][fold] if summary.exists() else None


def select_model(recipe, fold=None, original_ai=None, root=ROOT):
    """Explicit selection. The nine research checkpoints need a fold; there is no default."""
    if recipe == "historical":
        if fold is not None:
            raise ValueError("The historical classifier has no folds")
        from ..paths import original_ai_root
        base = Path(original_ai) if original_ai else original_ai_root()
        return ModelSpec("historical", None, base / "using_models" / "jersey" / "jersey_efficientnet_b0.pth", HISTORICAL_SHA256, "number", None,
                         "Recovered original checkpoint, fitted on the SoccerNet jersey training release. Initializer and training log have no verified "
                         "provenance (docs/jersey-audit.md).")
    if recipe not in STUDIES:
        raise ValueError(f"Unknown recipe {recipe!r}. Choose from {['historical', *STUDIES]}")
    if fold is None or str(fold) not in FOLDS:
        raise ValueError(f"Choose the held-out match explicitly from {FOLDS}; there is no default fold")
    study, head, width = STUDIES[recipe]
    fold = str(fold)
    published = _published(study, fold)
    expected = published.get("weights_epoch15_sha256") if published else None
    others = ", ".join(f for f in FOLDS if f != fold)
    return ModelSpec(recipe, fold, root / "runs" / study / "run" / f"fold-{fold}" / "weights-epoch-15.pt", expected, head, width,
                     f"ImageNet initialisation, fitted on tracklets from matches {others}. Match {fold} was held out. Epoch 15 of the registered recipe.", study)


def list_models(original_ai=None):
    return [select_model("historical", original_ai=original_ai)] + [select_model(r, f) for r in STUDIES for f in FOLDS]


def published_evidence(spec):
    """Published five-frame top-1 counts by exposure of the kit and number in fitting, read from the committed summary."""
    if spec.study is None:
        return None
    fold = _published(spec.study, spec.fold)
    exposure = (fold or {}).get("epoch15", {}).get("exposure")
    if not exposure:
        return None
    return {group: dict(n=arms["5"]["n"], top1=arms["5"]["top1"]) for group, arms in exposure.items() if "5" in arms}


def _pil(image, bgr=True):
    from PIL import Image
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError("A crop must be a non-empty H x W x 3 array or a PIL image")
    return Image.fromarray(np.ascontiguousarray(arr[:, :, ::-1] if bgr else arr))


class JerseyModel:
    """A checkpoint verified against its published hash and loaded strictly into the research architecture."""

    def __init__(self, spec, device="cpu", autocast=False):
        import torch
        from torchvision import models
        _, train, _ = research()
        if not spec.path.is_file():
            raise FileNotFoundError(f"Checkpoint for {spec.label} not found. It is a private artifact and is not part of the repository.")
        if spec.expected_sha256 is None:
            raise ValueError(f"No published hash is available for {spec.label}; refusing to load an unverified checkpoint")
        self.sha256 = sha256(spec.path)
        if self.sha256 != spec.expected_sha256:
            raise ValueError(f"Checkpoint hash mismatch for {spec.label}")
        self.spec, self.device, self.autocast = spec, torch.device(device), autocast
        if spec.recipe == "historical":
            ck = torch.load(spec.path, map_location="cpu", weights_only=True)
            width, self.input_size = int(ck["num_classes"]), tuple(ck["input_size"])
            state = ck["model_state_dict"]
            model = models.efficientnet_b0(weights=None)
            model.classifier = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(1280, width))
        else:
            state, width, self.input_size = torch.load(spec.path, map_location="cpu", weights_only=True), spec.width, (256, 128)
            model = train.build_model(None, 0.4, 42, spec.head)
        model.load_state_dict(state, strict=True)
        if not all(bool(torch.isfinite(v.float()).all()) for v in state.values() if torch.is_tensor(v)):
            raise ValueError(f"Non-finite weights in {spec.label}")
        with torch.inference_mode():
            out = model.eval()(torch.zeros(1, 3, *self.input_size))
        if out.shape[1] != width:
            raise ValueError(f"Output width {out.shape[1]} differs from the expected {width}")
        self.model = model.to(self.device, memory_format=torch.channels_last).eval()
        self.transform = train.transforms_for(False, self.input_size)
        self.numbers = 100

    def description(self):
        s = self.spec
        return dict(recipe=s.recipe, fold=s.fold, architecture="torchvision efficientnet_b0", head=s.head, input_size=list(self.input_size),
                    checkpoint_sha256=self.sha256, hash_verified_against="published summary" if s.study else "research replay constant",
                    fitting_exposure=s.fitting_exposure, device=str(self.device), precision="bfloat16 autocast" if self.autocast else "float32")

    def number_logits(self, images, batch=64, bgr=True):
        """(n, 100) float32 values in the research number space, scored in the research order."""
        import torch
        _, train, _ = research()
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                x = torch.stack([self.transform(_pil(im, bgr)) for im in images[i:i + batch]])
                x = x.to(self.device).contiguous(memory_format=torch.channels_last)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast and self.device.type == "cuda"):
                    out.append(train.to_numbers(self.model(x), self.spec.head).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 100), np.float32)


@dataclass
class TrackletResult:
    status: str                    # number | abstain | unreadable
    number: int | None             # only when status == "number"
    candidate_number: int | None   # best number excluding invalid class zero, always reported
    confidence: float | None
    top_k: list
    class_zero_probability: float
    thresholds: dict
    frame_budget: object
    frames_available: int
    frames_used: int
    frame_positions: list
    mode: str
    aggregation: str
    model: dict
    published_evidence: dict | None
    advisory: bool = True
    overwrites_track_id: bool = False
    notice: str = GENERALIZATION_NOTICE
    warnings: list = field(default_factory=list)

    def to_dict(self):
        return dict(self.__dict__)


def mean_probability(logits):
    """Research aggregation: float64 softmax per frame, mean over frames."""
    chosen = np.asarray(logits, dtype=np.float64)
    p = np.exp(chosen - chosen.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)).mean(axis=0)


def positions_for(n, budget):
    """Registered rank-uniform positions for an offline, complete tracklet."""
    research_lomo = research()[0]
    return list(range(n)) if budget == "full" else research_lomo.uniform_indices(n, int(budget))


def decide(q, low=REGISTERED_LOW, high=REGISTERED_HIGH):
    """Registered decision. Returns UNKNOWN (-1, unreadable), ABSTAIN (-2) or the number."""
    return int(research()[2].cutoffs(np.asarray(q)[None], low, high)[0])


class JerseyReader:
    def __init__(self, model, low=REGISTERED_LOW, high=REGISTERED_HIGH, batch=64, top_k=5):
        self.model, self.low, self.high, self.batch, self.top_k = model, low, high, batch, top_k

    def result_from_logits(self, logits, positions, frames_available, budget, mode, probabilities=None):
        q = mean_probability(logits) if probabilities is None else np.asarray(probabilities)
        decision = decide(q, self.low, self.high)
        order = [int(i) for i in np.argsort(-q, kind="stable") if i > 0][: self.top_k]
        candidate = order[0]
        status = {-1: "unreadable", -2: "abstain"}.get(decision, "number")
        warnings = []
        if mode == "causal_online":
            warnings.append("Causal online estimate: sampled from the frames seen so far. The registered offline policy and its published results do not apply.")
        if int(q.argmax()) == 0:
            warnings.append("Invalid class zero held the highest probability; the candidate is the best valid number.")
        return TrackletResult(
            status=status, number=decision if status == "number" else None, candidate_number=candidate, confidence=float(q[candidate]),
            top_k=[dict(number=i, probability=float(q[i])) for i in order], class_zero_probability=float(q[0]),
            thresholds=dict(low=self.low, high=self.high, source="registered historical decision rule (jersey_game8_rules.decide)"),
            frame_budget=budget, frames_available=frames_available, frames_used=len(positions), frame_positions=[int(p) for p in positions],
            mode=mode, aggregation="mean_probability" if probabilities is None else "mean_probability_streaming", model=self.model.description(),
            published_evidence=published_evidence(self.model.spec), warnings=warnings)

    def read_tracklet(self, crops, budget=5, bgr=True):
        """Offline: the complete tracklet is known, so the registered uniform positions apply. budget is 1, 5, 25 or 'full'."""
        if not len(crops):
            raise ValueError("Empty tracklet")
        positions = positions_for(len(crops), budget)
        logits = self.model.number_logits([crops[i] for i in positions], self.batch, bgr)
        return self.result_from_logits(logits, positions, len(crops), budget, "offline_full" if budget == "full" else "offline_registered")

    def read_online(self, crops_so_far, budget=5, bgr=True):
        """Causal: only frames seen so far. Positions follow the same rule over the prefix and are recomputed as the track grows."""
        if not len(crops_so_far):
            raise ValueError("No frames observed yet")
        positions = positions_for(len(crops_so_far), budget)
        logits = self.model.number_logits([crops_so_far[i] for i in positions], self.batch, bgr)
        return self.result_from_logits(logits, positions, len(crops_so_far), budget, "causal_online")
