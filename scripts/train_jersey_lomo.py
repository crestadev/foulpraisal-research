"""Fit and score one leave-one-match-out fold of the historical jersey recipe, or time a short pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import PIL

if __package__:
    from . import jersey_lomo as lomo
    from .build_jersey_cohort import public_hash, write_new
    from .index_jersey_archive import ZIP_SHA, members_by_track, sha
    from .measure_jersey_budgets import code_hash, cpu_name
else:
    import jersey_lomo as lomo
    from build_jersey_cohort import public_hash, write_new
    from index_jersey_archive import ZIP_SHA, members_by_track, sha
    from measure_jersey_budgets import code_hash, cpu_name

MEAN, STD = [.485, .456, .406], [.229, .224, .225]
ARMS = (1, 5, 25)


def transforms_for(train, size, colour=None):
    from torchvision import transforms as T
    colour = colour or dict(hue=.05, grayscale_p=.1)
    if not train:
        return T.Compose([T.Resize(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    # Order and parameters of the historical fitting script.
    return T.Compose([T.Resize(size), T.RandomAffine(degrees=10, translate=(.08, .08), scale=(.85, 1.15), shear=5),
                      T.RandomPerspective(distortion_scale=.15, p=.3),
                      T.ColorJitter(brightness=.4, contrast=.4, saturation=.3, hue=colour["hue"]),
                      T.RandomGrayscale(p=colour["grayscale_p"]),
                      T.GaussianBlur(kernel_size=3, sigma=(.1, 1.5)), T.ToTensor(), T.Normalize(MEAN, STD),
                      T.RandomErasing(p=.3, scale=(.02, .2))])


def read_frames(archive, members, crops, by_id, keys, budget):
    """JPEG bytes at rank-uniform positions, checked against the indexed digests."""
    frames = {}
    for key in keys:
        items = members[key]
        if len(items) != by_id[key]["frames"] or 32*len(items) != len(crops[key]):
            raise ValueError("Crop roster differs from the index")
        frames[key] = []
        for j in lomo.uniform_indices(len(items), budget):
            raw = archive.read(items[j][1])
            if hashlib.sha256(raw).digest() != crops[key][32*j:32*j+32]:
                raise ValueError("Unexpected crop bytes")
            frames[key].append(raw)
    return frames


def decode(transform, raw):
    with Image.open(io.BytesIO(raw)) as image:
        return transform(image.convert("RGB"))


class Crops:
    """Fitting dataset for loader worker processes: JPEG bytes and label in, augmented tensor out."""

    def __init__(self, samples, size, colour=None):
        self.samples, self.transform = samples, transforms_for(True, size, colour)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        raw, label = self.samples[i]
        return decode(self.transform, raw), label


class Draw:
    """One epoch's sample order, replaced between epochs while the worker processes persist."""
    indices = ()

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def fit_loader(samples, size, draw, batch, workers, device, colour=None):
    from torch.utils.data import DataLoader
    return DataLoader(Crops(samples, size, colour), batch_size=batch, sampler=draw, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=device.type == "cuda")


def batches(pool, samples, transform, size):
    """Decode and transform in threads, keeping one batch ahead of the model."""
    import torch

    def build(chunk):
        images = list(pool.map(lambda sample: decode(transform, sample[0]), chunk))
        return torch.stack(images), torch.tensor([sample[1] for sample in chunk])
    with ThreadPoolExecutor(1) as feeder:
        pending = None
        for i in range(0, len(samples), size):
            following = feeder.submit(build, samples[i:i+size])
            if pending is not None:
                yield pending.result()
            pending = following
        if pending is not None:
            yield pending.result()


def build_model(init, dropout, seed, head="number"):
    import torch
    from torchvision import models
    model = models.efficientnet_b0(weights=None)
    if init:
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True), strict=True)
    torch.manual_seed(seed)
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(1280, 20 if head == "digits" else 100))
    return model.to(memory_format=torch.channels_last)


def to_numbers(out, head):
    """Whole-number log-probabilities over 100 slots. The digit head scores number 10*tens+units, tens 0 meaning none."""
    if head == "number":
        return out
    p = out.float()
    joint = (p[:, :10].log_softmax(1)[:, :, None] + p[:, 10:].log_softmax(1)[:, None, :]).reshape(len(p), 100).clone()
    joint[:, 0] = -30.
    return joint


def make_loss(head, smoothing):
    import torch
    ce = torch.nn.CrossEntropyLoss(label_smoothing=smoothing)
    if head == "number":
        return ce
    return lambda out, y: ce(out[:, :10].float(), y // 10) + ce(out[:, 10:].float(), y % 10)


def train_step(model, optimizer, criterion, x, y, device, head="number"):
    import torch
    x = x.to(device).contiguous(memory_format=torch.channels_last)
    y = y.to(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
        loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    return float(loss), int((to_numbers(logits, head).argmax(dim=1) == y).sum())


def score(model, pool, frames, transform, device, batch, head="number"):
    """Logits for every stored frame of every tracklet."""
    import torch
    samples = [(raw, 0) for key in frames for raw in frames[key]]
    out = []
    model.eval()
    with torch.inference_mode():
        for x, _ in batches(pool, samples, transform, batch):
            x = x.to(device).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out.append(to_numbers(model(x), head).float().cpu().numpy())
    logits = np.concatenate(out)
    bounds = np.cumsum([0] + [len(v) for v in frames.values()])
    return {key: logits[a:b] for key, a, b in zip(frames, bounds, bounds[1:])}


def peak_memory_mb():
    """Peak working set and peak committed memory of this process."""
    if os.name != "nt":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        return dict(working_set=peak, committed=peak)
    import ctypes
    from ctypes import wintypes
    names = ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
             "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in names]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return dict(working_set=counters.PeakWorkingSetSize/2**20, committed=counters.PeakPagefileUsage/2**20)


def system_memory_mb():
    """Free physical memory and remaining commit of the whole machine, including loader workers."""
    if os.name != "nt":
        return None
    import ctypes
    names = ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual",
             "ullAvailVirtual", "ullAvailExtendedVirtual")

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in names]
    status = Status()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return dict(available_physical=status.ullAvailPhys/2**20, commit_limit=status.ullTotalPageFile/2**20,
                commit_available=status.ullAvailPageFile/2**20)


def gpu_memory_mb(device):
    import torch
    if device.type != "cuda":
        return None
    return dict(peak_allocated=torch.cuda.max_memory_allocated()/2**20, peak_reserved=torch.cuda.max_memory_reserved()/2**20,
                total=torch.cuda.get_device_properties(0).total_memory/2**20)


def environment(device):
    import torch
    import torchvision
    gpu = device.type == "cuda"
    return dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), device=device.type,
                gpu=torch.cuda.get_device_name(0) if gpu else None, cuda=torch.version.cuda if gpu else None,
                cudnn=torch.backends.cudnn.version() if gpu else None,
                torch=str(torch.__version__), torchvision=str(torchvision.__version__), numpy=np.__version__,
                pillow=PIL.__version__, precision="bfloat16 autocast" if gpu else "float32")


def source(args):
    rows, crops = lomo.link(args.index, args.tracking, args.manifest)
    lomo.assign_teams(rows)
    if sha(args.archive) != ZIP_SHA["train"]:
        raise ValueError("Unexpected training archive")
    return rows, crops


def pilot(args):
    """Time data preparation, optimizer steps and scoring on exposed tracks. No held-out score is computed."""
    import torch
    rows, crops = source(args)
    by_id = {r["id"]: r for r in rows}
    known = [r["id"] for r in rows if lomo.stratum(r) == "known"][:args.tracklets]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    size = [256, 128]
    start = time.perf_counter()
    with ZipFile(args.archive) as z:
        members = members_by_track(z, "train")
        listed = time.perf_counter() - start
        start = time.perf_counter()
        frames = read_frames(z, members, crops, by_id, known, args.frames)
    samples = [(raw, by_id[key]["label"]) for key in known for raw in frames[key]]
    out = dict(scope="Timing only on exposed fitting tracks; no accuracy is reported", environment=environment(device),
               driver_sha256=code_hash(__file__), tracklets=len(known), images=len(samples),
               archive_listing_seconds=listed, verified_read_ms_per_image=1000*(time.perf_counter()-start)/len(samples),
               mean_jpeg_bytes=sum(len(s[0]) for s in samples)/len(samples), transform={}, optimizer_step=[],
               forward_only=[], end_to_end=[], loader=[])
    for name, transform in (("fit", transforms_for(True, size)), ("score", transforms_for(False, size))):
        start = time.perf_counter()
        for raw, _ in samples[:256]:
            decode(transform, raw)
        row = dict(single_thread_ms_per_image=1000*(time.perf_counter()-start)/256, images_per_second_by_threads={})
        for workers in args.data_threads:
            with ThreadPoolExecutor(workers) as pool:
                start = time.perf_counter()
                list(pool.map(lambda sample: decode(transform, sample[0]), samples))
                row["images_per_second_by_threads"][str(workers)] = len(samples)/(time.perf_counter()-start)
        out["transform"][name] = row
    model = build_model(args.init, .4, 42).to(device)
    out["parameters"] = sum(p.numel() for p in model.parameters())
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    transform = transforms_for(True, size)
    largest = max(args.batch)
    x = torch.stack([decode(transform, raw) for raw, _ in samples[:largest]])
    y = torch.tensor([label for _, label in samples[:largest]])
    for batch in sorted(args.batch):
        for threads in args.threads:
            torch.set_num_threads(threads)
            model.train()
            times = []
            for _ in range(args.steps):
                start = time.perf_counter()
                train_step(model, optimizer, criterion, x[:batch], y[:batch], device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            seconds = float(np.median(times[1:]))
            out["optimizer_step"].append(dict(batch=batch, threads=threads, seconds=seconds,
                                              images_per_second=batch/seconds, peak_memory_mb=peak_memory_mb(),
                                              gpu_memory_mb=gpu_memory_mb(device)))
            print(json.dumps(out["optimizer_step"][-1]), flush=True)
    model.eval()
    for threads in args.threads:
        torch.set_num_threads(threads)
        times = []
        with torch.inference_mode():
            for _ in range(4):
                start = time.perf_counter()
                model(x[:64].to(device).contiguous(memory_format=torch.channels_last))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        out["forward_only"].append(dict(batch=64, threads=threads, images_per_second=64/float(np.median(times[1:]))))
    for spec in args.loop:
        batch, threads, workers = (int(v) for v in spec.split(","))
        torch.set_num_threads(threads)
        draw = lomo.balanced_draw([label for _, label in samples], batch*args.loop_steps, np.random.default_rng(0))
        model.train()
        with ThreadPoolExecutor(workers) as pool:
            start = time.perf_counter()
            for images, labels in batches(pool, [samples[i] for i in draw], transform, batch):
                train_step(model, optimizer, criterion, images, labels, device)
            fit_rate = len(draw)/(time.perf_counter() - start)
            start = time.perf_counter()
            score(model, pool, frames, transforms_for(False, size), device, 64)
            score_rate = len(samples)/(time.perf_counter() - start)
        out["end_to_end"].append(dict(batch=batch, threads=threads, data_threads=workers, fit_images_per_second=fit_rate,
                                      score_images_per_second=score_rate, peak_memory_mb=peak_memory_mb()))
        print(json.dumps(out["end_to_end"][-1]), flush=True)
    for workers in args.workers:
        draw = Draw()
        draw.indices = lomo.balanced_draw([label for _, label in samples], args.loader_batch*args.loader_steps,
                                          np.random.default_rng(0)).tolist()
        before = system_memory_mb()
        loader = fit_loader(samples, size, draw, args.loader_batch, workers, device)
        model.train()
        start, marks = time.perf_counter(), []
        for images, labels in loader:
            train_step(model, optimizer, criterion, images, labels, device)
            marks.append(time.perf_counter())
        after = system_memory_mb()
        # Batches prefetched during start-up arrive faster than the workers produce them.
        skip = min(2*workers + 2, len(marks) - 2)
        out["loader"].append(dict(
            batch=args.loader_batch, workers=workers, steps=len(marks), startup_seconds=marks[0]-start,
            fit_images_per_second=args.loader_batch*(len(marks)-1-skip)/(marks[-1]-marks[skip]),
            commit_taken_mb=before["commit_available"]-after["commit_available"] if before else None,
            system_memory_mb=after, gpu_memory_mb=gpu_memory_mb(device)))
        print(json.dumps(out["loader"][-1]), flush=True)
        del loader
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, out)


def summarize(scores, by_id, fold_rows, kits):
    """Top-k counts on known tracks for each partition and arm, with held-out strata by squad and exposure."""
    fit = [by_id[k] for k in fold_rows["fit"]]
    out = dict(fit={"5": lomo.rank_counts(scores["fit"], by_id, 5, 5)})
    for name in ("inner", "held_out"):
        out[name] = {str(k): lomo.rank_counts(scores[name], by_id, k, ARMS[-1]) for k in ARMS}
    held = [by_id[k] for k in fold_rows["held_out"] if by_id[k]["label"] != -1]
    seen = {r["id"]: lomo.exposure(r, fit, kits) for r in held}
    strata = {f"squad_{name}": (lambda r, name=name: lomo.squad(r) == name) for name in sorted({lomo.squad(r) for r in held})}
    for key in ("number_in_fit", "kit_in_fit", "kit_number_in_fit"):
        strata[key] = lambda r, key=key: seen[r["id"]][key]
        strata["not_"+key] = lambda r, key=key: not seen[r["id"]][key]
    out["held_out_strata"] = {name: {str(k): lomo.rank_counts(scores["held_out"], by_id, k, ARMS[-1], keep)
                                     for k in ARMS} for name, keep in strata.items()}
    return out


def fit(args):
    import torch
    cfg = json.loads(args.protocol.read_text())
    public = json.loads(lomo.PROVENANCE.read_text())
    rows, crops = source(args)
    parent = json.loads(lomo.PROTOCOL.read_text())
    registered = public_hash(cfg) == public["protocol_sha256"] or (
        public_hash(parent) == public["protocol_sha256"] and lomo.derived_from_parent(cfg, parent))
    if (public_hash(rows) != public["roster_sha256"] or not registered
            or sha(args.init) != cfg["initialization"]["sha256"]):
        raise ValueError("Roster, protocol or initialization differs from the registered study")
    t, e = cfg["training"], cfg["evaluation"]
    by_id = {r["id"]: r for r in rows}
    fold = lomo.build_folds(rows, cfg["seed"], cfg["inner_fraction"])[args.fold]
    lomo.check_fold(args.fold, fold, rows, crops)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != t["device"] or environment(device)["precision"] != t["precision"]:
        raise ValueError("The registered device is unavailable")
    torch.set_num_threads(t["cpu_threads"])
    torch.backends.cudnn.benchmark = True
    spec = dict(study=cfg["id"], fold=args.fold, protocol_sha256=public_hash(cfg), roster_sha256=public_hash(rows),
                driver_sha256=code_hash(__file__), folds_sha256=code_hash(lomo.__file__), environment=environment(device))
    run = args.run/f"fold-{args.fold}"
    if args.output.exists() or (run/"scores.npz").exists():
        raise FileExistsError("This fold already has saved scores or a published summary")
    run.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as z:
        members = members_by_track(z, "train")
        frames = dict(train=read_frames(z, members, crops, by_id, fold["fit"], t["frames_per_tracklet"]),
                      fit=read_frames(z, members, crops, by_id, fold["fit"], 5),
                      inner=read_frames(z, members, crops, by_id, fold["inner"], ARMS[-1]),
                      held_out=read_frames(z, members, crops, by_id, fold["held_out"], ARMS[-1]))
    samples = [(raw, by_id[key]["label"]) for key in fold["fit"] for raw in frames["train"][key]]
    labels = [label for _, label in samples]
    size = list(cfg["model"]["input_size"])
    score_transform = transforms_for(False, size)
    head = cfg["model"].get("head", "number")
    model = build_model(args.init, cfg["model"]["dropout"], t["head_seed"], head).to(device)
    criterion = make_loss(head, t["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["cosine_epochs"])
    state, log = run/"state.pt", []
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("Saved fold was produced under a different specification")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        log = saved["log"]
    five = {name: {key: [raws[lomo.uniform_indices(by_id[key]["frames"], ARMS[-1]).index(i)]
                         for i in lomo.uniform_indices(by_id[key]["frames"], 5)]
                   for key, raws in frames[name].items()} for name in ("inner", "held_out")}
    print(f"Fold {args.fold}: {len(samples)} pooled fitting frames, {len(log)}/{t['epochs']} epochs complete", flush=True)
    draw = Draw()
    loader = fit_loader(samples, size, draw, t["batch"], t["data_workers"], device, cfg.get("augmentation"))
    with ThreadPoolExecutor(t["data_threads"]) as pool:
        for epoch in range(len(log)+1, t["epochs"]+1):
            seed = lomo.epoch_seed(cfg["seed"], args.fold, epoch)
            torch.manual_seed(seed % 2**31)
            draw.indices = lomo.balanced_draw(labels, t["presentations_per_epoch"], np.random.default_rng(seed)).tolist()
            model.train()
            start, loss_sum, hits = time.perf_counter(), 0., 0
            for x, y in loader:
                loss, correct = train_step(model, optimizer, criterion, x, y, device, head)
                loss_sum += loss*len(y)
                hits += correct
            seconds = time.perf_counter()-start
            row = dict(epoch=epoch, learning_rate=optimizer.param_groups[0]["lr"], loss=loss_sum/len(draw),
                       frame_accuracy=hits/len(draw), fit_seconds=seconds, images_per_second=len(draw)/seconds)
            scheduler.step()
            start = time.perf_counter()
            for name in ("inner", "held_out"):
                counts = lomo.rank_counts(score(model, pool, five[name], score_transform, device, e["batch"], head), by_id, 5, 5)
                row[f"{name}_five_frame_top1"] = counts["top1"]/counts["n"]
            row["score_seconds"] = time.perf_counter()-start
            log.append(row)
            torch.save(model.state_dict(), run/f"weights-epoch-{epoch:02d}.pt")
            torch.save(dict(spec=spec, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), log=log), run/"state.tmp")
            os.replace(run/"state.tmp", state)
            (run/"epochs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in log), encoding="utf-8")
            print(json.dumps(row), flush=True)
        del loader
        start = time.perf_counter()
        scores = {name: score(model, pool, frames[name], score_transform, device, e["batch"], head)
                  for name in lomo.PARTITIONS}
        final_seconds = time.perf_counter()-start
    kept = [key for name in ("inner", "held_out") for key in fold[name]]
    with (run/"scores.npz").open("xb") as stream:
        np.savez_compressed(stream, ids=np.array(kept), lengths=np.array([len(frames[n][k]) for n in ("inner", "held_out") for k in fold[n]]),
                            logits=np.concatenate([scores[n][k] for n in ("inner", "held_out") for k in fold[n]]))
    write_new(args.output, dict(
        spec, scope="Exposed-release leave-one-match-out fold. Development evidence, not independent validation",
        tracklets={name: len(fold[name]) for name in lomo.PARTITIONS}, fitting_pool_frames=len(samples),
        presentations=sum(t["presentations_per_epoch"] for _ in log),
        parameters=sum(p.numel() for p in model.parameters()), epochs=log,
        fit_seconds=sum(r["fit_seconds"] for r in log), final_scoring_seconds=final_seconds,
        scored_frames={name: sum(len(v) for v in frames[name].values()) for name in lomo.PARTITIONS},
        peak_memory_mb=peak_memory_mb(), gpu_memory_mb=gpu_memory_mb(device),
        final=summarize(scores, by_id, fold, cfg["kits"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for op in ("pilot", "fit"):
        p = sub.add_parser(op)
        for name in ("archive", "index", "tracking", "manifest"):
            p.add_argument(name, type=Path)
    p = sub.choices["pilot"]
    p.add_argument("output", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--tracklets", type=int, default=64)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--loop-steps", type=int, default=12)
    p.add_argument("--batch", type=int, nargs="+", default=[32, 64])
    p.add_argument("--threads", type=int, nargs="+", default=[8, 16, 24])
    p.add_argument("--data-threads", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--loop", nargs="*", default=["32,8,8", "32,16,8"])
    p.add_argument("--workers", type=int, nargs="*", default=[])
    p.add_argument("--loader-batch", type=int, default=256)
    p.add_argument("--loader-steps", type=int, default=80)
    p = sub.choices["fit"]
    for name in ("init", "run", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--protocol", type=Path, default=lomo.PROTOCOL)
    p.add_argument("--fold", choices=lomo.GAMES, required=True)
    a = parser.parse_args()
    (pilot if a.op == "pilot" else fit)(a)
