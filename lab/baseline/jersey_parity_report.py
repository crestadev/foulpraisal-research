"""Record inference parity between the lab jersey interface and the research scoring code, on identical synthetic JPEG crops.

Synthetic noise crops test numerical identity of the implementation. They say nothing about recognition accuracy.
"""
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from service.jersey import inference as jr  # noqa: E402

RESULTS = LAB / "baseline" / "results"


def crops(n, seed):
    rng = np.random.default_rng(seed)
    raws = []
    for _ in range(n):
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (int(rng.integers(70, 140)), int(rng.integers(30, 70)), 3), dtype=np.uint8)).save(buf, "JPEG", quality=90)
        raws.append(buf.getvalue())
    return raws, [Image.open(io.BytesIO(r)).convert("RGB") for r in raws]


def research_logits(spec, raws):
    import torch
    _, train, _ = jr.research()
    if spec.recipe == "historical":
        from torchvision import models, transforms
        ck = torch.load(spec.path, weights_only=True, map_location="cpu")
        model = models.efficientnet_b0(weights=None)
        model.classifier = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(1280, ck["num_classes"]))
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.to(memory_format=torch.channels_last).eval()
        tfm = transforms.Compose([transforms.Resize(ck["input_size"]), transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        with torch.inference_mode():
            x = torch.stack([tfm(Image.open(io.BytesIO(r)).convert("RGB")) for r in raws]).contiguous(memory_format=torch.channels_last)
            return model(x).float().numpy()
    model = train.build_model(None, 0.4, 42, spec.head)
    model.load_state_dict(torch.load(spec.path, map_location="cpu", weights_only=True), strict=True)
    with ThreadPoolExecutor(2) as pool:
        return train.score(model, pool, {"t": raws}, train.transforms_for(False, (256, 128)), torch.device("cpu"), 64, spec.head)["t"]


def main():
    raws, images = crops(12, seed=21)
    rows = []
    for spec in jr.list_models(os.environ["FOULPRAISAL_ORIGINAL_AI"]):
        ours = jr.JerseyModel(spec).number_logits(images)
        theirs = research_logits(spec, raws)
        rows.append(dict(model=spec.label, head=spec.head, checkpoint_sha256=spec.expected_sha256, hash_verified=True, crops=len(raws),
                         identical=bool(np.array_equal(ours, theirs)), max_abs_difference=float(np.abs(ours - theirs).max()),
                         published_evidence_five_frame=jr.published_evidence(spec)))
    report = dict(scope="Numerical parity on identical synthetic crops (CPU, float32). Not recognition accuracy.", comparison="research train_jersey_lomo.score / replay_jersey construction",
                  decision_rule=dict(low=jr.REGISTERED_LOW, high=jr.REGISTERED_HIGH, source="registered historical rule, unchanged"),
                  all_identical=all(r["identical"] for r in rows), models=rows, notice=jr.GENERALIZATION_NOTICE)
    (RESULTS / "jersey-inference-parity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("models", "notice")}), [r["model"] for r in rows if not r["identical"]])


if __name__ == "__main__":
    main()
