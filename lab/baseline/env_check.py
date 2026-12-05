"""Environment check for the demo: library versions, CUDA, model hashes and GPU inference on synthetic input.

Loads the original application's detector, ReID extractor and jersey checkpoint from the read-only reference tree.
Inputs are random or synthetic, so the timings describe the environment and the outputs say nothing about accuracy.
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import original_ai_root
ORIGINAL = original_ai_root()
sys.path[:0] = [str(LAB / "compat"), str(ORIGINAL / "YOLO26"), str(ORIGINAL / "ByteTrack"), str(ORIGINAL / "scripts")]

import numpy as np
import torch
import torchvision

MODELS = {
    "detector_best": ORIGINAL / "using_models/yolo_detection/best.pt",
    "detector_base": ORIGINAL / "using_models/yolo_detection/yolo26s.pt",
    "reid_osnet_x0_25": ORIGINAL / "using_models/reid/osnet_x0_25_soccernet.pth",
    "jersey_legacy": ORIGINAL / "using_models/jersey/jersey_efficientnet_b0.pth",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def version(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "present")
    except Exception as error:
        return f"unavailable: {type(error).__name__}: {error}"


def timed(fn, repeats):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1000


def main(output):
    report = dict(python=platform.python_version(), platform=platform.platform(),
                  libraries={n: version(n) for n in ("torch", "torchvision", "numpy", "cv2", "ultralytics", "torchreid",
                                                    "lap", "scipy", "sklearn", "pandas", "PIL")})
    report["cuda"] = dict(available=torch.cuda.is_available(), built=torch.version.cuda)
    if not torch.cuda.is_available():
        output.write_text(json.dumps(report, indent=1))
        raise SystemExit("CUDA unavailable")
    props = torch.cuda.get_device_properties(0)
    arch = f"sm_{props.major}{props.minor}"
    report["cuda"].update(device=props.name, total_memory_mb=props.total_memory / 2**20, capability=arch,
                          architecture_compiled=arch in torch.cuda.get_arch_list())
    report["model_sha256"] = {k: sha(v) for k, v in MODELS.items()}
    torch.cuda.reset_peak_memory_stats()

    from ultralytics import YOLO
    detector = YOLO(str(MODELS["detector_best"]))
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    run = lambda: detector.predict(frame, conf=0.1, verbose=False, device=0)
    result = run()[0]
    report["detector"] = dict(classes=detector.names, input_frame="1920x1080 random noise", boxes_on_noise=int(len(result.boxes)),
                              ms_per_frame=timed(run, 20), device=str(next(detector.model.parameters()).device))

    from deep_reid_extractor import DeepReIDExtractor
    import deep_reid_extractor
    extractor = DeepReIDExtractor()
    if not deep_reid_extractor.TORCHREID_AVAILABLE:
        report["reid"] = dict(error="torchreid unavailable: the extractor fell back to a substitute CNN")
        output.write_text(json.dumps(report, indent=1, default=str))
        raise SystemExit(report["reid"]["error"])
    boxes = np.array([[100 + 90 * i, 200, 160 + 90 * i, 360] for i in range(18)], dtype=np.float32)
    features = extractor.extract(frame, boxes)
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
                                           np.dtypes.Int64DType]):
        saved = torch.load(MODELS["reid_osnet_x0_25"], map_location="cpu", weights_only=True)
    saved = saved.get("state_dict", saved)
    saved = {k.removeprefix("module."): v for k, v in saved.items() if not k.startswith("classifier")}
    live = extractor.model.state_dict()
    matched = [k for k, v in saved.items() if k in live and live[k].shape == v.shape and torch.equal(live[k].cpu(), v)]
    if not saved or len(matched) < len(saved):
        report["reid"] = dict(error=f"fine-tuned weights not fully loaded: {len(matched)} of {len(saved)} backbone tensors match")
        output.write_text(json.dumps(report, indent=1, default=str))
        raise SystemExit(report["reid"]["error"])
    report["reid"] = dict(feature_shape=list(np.asarray(features).shape), finite=bool(np.isfinite(features).all()),
                          backbone=type(extractor.model).__name__, torchreid_available=True,
                          checkpoint_backbone_tensors=len(saved), tensors_identical_to_checkpoint=len(matched),
                          device=str(extractor.device), ms_per_18_crops=timed(lambda: extractor.extract(frame, boxes), 20))

    checkpoint = torch.load(MODELS["jersey_legacy"], map_location="cuda", weights_only=True)
    model = torchvision.models.efficientnet_b0(weights=None)
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(.4), torch.nn.Linear(1280, checkpoint["num_classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.cuda().eval()
    batch = torch.randn(32, 3, *checkpoint["input_size"], device="cuda")
    with torch.inference_mode():
        out = model(batch)
        report["jersey_legacy"] = dict(checkpoint_keys=sorted(checkpoint), val_acc=checkpoint.get("val_acc"), output_shape=list(out.shape),
                                       finite=bool(torch.isfinite(out).all()),
                                       ms_per_batch32=timed(lambda: model(batch), 20))
    report["cuda"]["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    output.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    main(out)
