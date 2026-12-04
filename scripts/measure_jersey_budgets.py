"""Measure independent, blinded crop-to-decision requests under the registered policies."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sqlite3
import time
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
import PIL

if __package__:
    from .build_jersey_cohort import PROTOCOL, order, public_hash
    from .index_jersey_archive import ZIP_SHA, members_by_track, sha
else:
    from build_jersey_cohort import PROTOCOL, order, public_hash
    from index_jersey_archive import ZIP_SHA, members_by_track, sha


def selected_indices(n, arm):
    if n < 1:
        raise ValueError("An enrolled tracklet must have observations")
    if arm == "one":
        return [(n-1)//2]
    if arm == "full":
        return list(range(n))
    if arm in ("prefix5","early5"):
        return list(range(min(n,5)))
    if arm == "five":
        return list(range(n)) if n <= 5 else [i*(n-1)//4 for i in range(5)]
    raise ValueError(f"Unknown arm {arm}")


def decisions(probabilities, cfg):
    q = probabilities.mean(axis=0,dtype=np.float64)
    best = int(q.argmax())
    votes = Counter(probabilities.argmax(axis=1).tolist())
    candidates = {"mean":best,"plurality":votes.most_common(1)[0][0]}
    out = {}
    for key, label in candidates.items():
        if q[best] < cfg["unknown_below"]:
            out[key] = -1
        elif 1 <= label <= 99 and q[label] >= cfg["number_at_least"]:
            out[key] = int(label)
        else:
            out[key] = None
    return out


def can_stop(probabilities, cfg):
    if len(probabilities) < cfg["stop_min_frames"]:
        return False
    q = probabilities.mean(axis=0,dtype=np.float64)
    best = int(q.argmax())
    last = probabilities[-cfg["stop_consecutive"]:].argmax(axis=1)
    return bool(1 <= best <= 99 and q[best] >= cfg["stop_confidence"] and np.all(last==best))


def measure_request(items, arm, cfg, forward, fps):
    start = time.perf_counter()
    cpu = time.process_time()
    indices = selected_indices(len(items),arm)
    step = 1 if arm in ("prefix5","early5") else cfg["execution"]["batch_limit"]
    outputs, frame_ids = [], []
    model_seconds = 0.
    for i in range(0,len(indices),step):
        batch = [items[j] for j in indices[i:i+step]]
        proba, seconds = forward(batch)
        outputs.append(proba)
        model_seconds += seconds
        frame_ids.extend(t for t, _ in batch)
        if arm=="early5" and can_stop(np.concatenate(outputs),cfg["decisions"]):
            break
    scores = np.concatenate(outputs)
    answer = decisions(scores,cfg["decisions"])
    elapsed = time.perf_counter()-start
    cpu_seconds = time.process_time()-cpu
    record = dict(predictions=answer, frames=frame_ids, reads=len(frame_ids), batches=len(outputs),
                  wall_s=elapsed, forward_s=model_seconds, cpu_s=cpu_seconds,
                  observation_wait_s=(frame_ids[-1]-items[0][0])/fps if arm in ("early5","prefix5") else None)
    return record,scores


def expected_jobs(roster, cfg):
    jobs = []
    for rep in range(cfg["execution"]["timing_repetitions"]):
        active = [r for r in roster if rep==0 or r["timing_panel"]]
        for r in sorted(active,key=lambda r:order(cfg["split_seed"],"trial",rep,r["id"])):
            arms = sorted(cfg["arms"],key=lambda arm:order(cfg["split_seed"],"arm",r["id"],rep,arm))
            jobs.extend((r["id"],arm,rep) for arm in arms)
    return jobs


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def code_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()


def run(args):
    import torch
    import torchvision
    from torchvision import models, transforms

    cfg = json.loads(PROTOCOL.read_text())
    audit = json.loads((PROTOCOL.parent/"cohort.json").read_text())
    roster = json.loads(args.roster.read_text())
    if public_hash(roster)!=audit["roster_sha256"] or public_hash(cfg)!=audit["protocol_content_sha256"]:
        raise ValueError("Protocol or blinded roster differs from its published lock")
    if sha(args.zip)!=ZIP_SHA["test"] or sha(args.checkpoint)!=cfg["checkpoint_sha256"]:
        raise ValueError("Unexpected dataset or checkpoint")
    by_id = {r["id"]:r for r in roster}
    if len(by_id)!=len(roster) or len(by_id)!=audit["evaluation_tracklets"]:
        raise ValueError("Invalid enrollment")
    torch.set_num_threads(cfg["execution"]["cpu_threads"])
    torch.set_num_interop_threads(cfg["execution"]["interop_threads"])
    setup = time.perf_counter()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["num_classes"]!=100 or ck["epoch"]!=15:
        raise ValueError("Unexpected checkpoint specification")
    model = models.efficientnet_b0(weights=None)
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(1280,100))
    model.load_state_dict(ck["model_state_dict"],strict=True)
    model.to(memory_format=torch.channels_last).eval()
    transform = transforms.Compose([transforms.Resize(ck["input_size"]),transforms.ToTensor(),
                                    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    spec = dict(study=cfg["id"], checkpoint=cfg["checkpoint_sha256"], zip=ZIP_SHA["test"],
                protocol_sha256=public_hash(cfg), roster_sha256=public_hash(roster), driver_sha256=code_hash(__file__),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__), pillow=PIL.__version__,
                numpy=np.__version__, python=platform.python_version(), system=platform.platform(), cpu=cpu_name(),
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                batch_limit=cfg["execution"]["batch_limit"], device="CPU FP32 channels_last",
                input_size=ck["input_size"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    con = sqlite3.connect(args.output)
    try:
        with ZipFile(args.zip) as z, torch.inference_mode():
            all_groups = members_by_track(z,"test")
            groups = {key:all_groups[key] for key in by_id}
            del all_groups
            if any(len(groups[key])!=r["frames"] for key,r in by_id.items()):
                raise ValueError("Cohort crop inventory differs from ZIP")
            setup_s = time.perf_counter()-setup
            warm = time.perf_counter()
            for n in (1,5,cfg["execution"]["batch_limit"]):
                model(torch.zeros(n,3,*ck["input_size"]).contiguous(memory_format=torch.channels_last))
            warm_s = time.perf_counter()-warm
            con.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY, setup_s REAL, warmup_s REAL)")
            con.execute("CREATE TABLE IF NOT EXISTS requests (track TEXT, arm TEXT, rep INTEGER, session INTEGER, "
                        "metrics TEXT NOT NULL, scores BLOB, PRIMARY KEY(track,arm,rep))")
            config = json.dumps(spec,sort_keys=True)
            saved = con.execute("SELECT value FROM config WHERE id=1").fetchone()
            if saved is not None and saved[0]!=config:
                raise ValueError("Existing run has a different model, environment, roster or driver")
            jobs = expected_jobs(roster,cfg)
            done = set(con.execute("SELECT track,arm,rep FROM requests"))
            if done-set(jobs):
                raise ValueError("Unexpected saved requests")
            pending = [job for job in jobs if job not in done]
            if not pending:
                print(f"All {len(jobs)} registered requests already recorded")
                return
            with con:
                con.execute("INSERT OR IGNORE INTO config VALUES (1,?)",(config,))
                session = con.execute("INSERT INTO sessions(setup_s,warmup_s) VALUES (?,?)",(setup_s,warm_s)).lastrowid

            def forward(batch):
                tensors = []
                for _,info in batch:
                    with Image.open(io.BytesIO(z.read(info))) as image:
                        tensors.append(transform(image.convert("RGB")))
                x = torch.stack(tensors).contiguous(memory_format=torch.channels_last)
                t = time.perf_counter()
                probs = model(x).softmax(1).numpy()
                return probs,time.perf_counter()-t

            for i,(key,arm,rep) in enumerate(pending,1):
                stats,scores = measure_request(groups[key],arm,cfg,forward,by_id[key]["fps"])
                data = zlib.compress(scores.astype("<f4",copy=False).tobytes(),level=1) if rep==0 else None
                with con:
                    con.execute("INSERT INTO requests VALUES (?,?,?,?,?,?)",
                                (key,arm,rep,session,json.dumps(stats,allow_nan=False),data))
                if i%100==0:
                    print(f"Committed {len(done)+i}/{len(jobs)} blinded requests",flush=True)
        print(f"Complete: {len(jobs)} blinded requests",flush=True)
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("zip","checkpoint","roster","output"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
