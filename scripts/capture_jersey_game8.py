"""Cache frozen FP32 classifier logits and image measurements exclusively for game 8."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
import PIL

if __package__:
    from .build_jersey_cohort import PROTOCOL, ini, public_hash, source_tracks, write_new
    from .index_jersey_archive import ZIP_SHA, sha
else:
    from build_jersey_cohort import PROTOCOL, ini, public_hash, source_tracks, write_new
    from index_jersey_archive import ZIP_SHA, sha

SEQUENCES = tuple(f"SNMOT-{n}" for n in range(132,151))
MODEL_SHA = "7a65410ac141ba47e0027c9d8a81f3c069140d34d6007a36c43bbb0522999f3d"
QUALITY = ("width","height","laplacian_energy","intensity_sd")
BATCH = 64


def eligible_source(track_root, index_path, manifest_path):
    lock = json.loads((PROTOCOL.parent/"cohort.json").read_text())
    hashes = json.loads(manifest_path.read_text())
    if public_hash(hashes) != lock["tracking_metadata_sha256"] or lock["matches"]["development"] != ["8"]:
        raise ValueError("Unverified source metadata")
    windows = {}
    with TemporaryDirectory(prefix="jersey-game8-source-") as temp:
        root = Path(temp)
        for seq in SEQUENCES:
            for name in ("gt/gt.txt","seqinfo.ini","gameinfo.ini"):
                path = track_root / seq / name
                if sha(path) != hashes[f"test/{seq}/{name}"]:
                    raise ValueError(f"Unexpected metadata in {seq}")
                dest = root / seq / name
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(path,dest)
            info = ini(root/seq/"gameinfo.ini")
            if info["gameID"] != "8":
                raise ValueError("Source outside reserved game")
            windows[seq]=(info["gameTimeStart"].split(" - ")[0],int(info["clipStart"]),int(info["clipStop"]))
        sources, _, _ = source_tracks(root,"test")
    folds={str(seq):fold for fold,group in enumerate(np.array_split(SEQUENCES,5)) for seq in group}
    for a,(half,start,stop) in windows.items():
        for b,(other,left,right) in windows.items():
            if folds[a]!=folds[b] and half==other and max(start,left)<min(stop,right):
                raise ValueError("A source time interval crosses calibration folds")
    records={}
    db=sqlite3.connect(index_path.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        meta=dict(db.execute("SELECT key,value FROM meta"))
        if meta["zip"]!=ZIP_SHA["test"] or meta.get("complete")!="1211":
            raise ValueError("Invalid source-index inventory")
        for source in sources:
            if source["role"].split()[0] not in {"player","goalkeeper","goalkeepers"}:
                continue
            sigs=tuple(source["signatures"])
            query="SELECT id,label,frames,crop_hashes FROM tracks WHERE geometry IN ("+",".join("?"*len(sigs))+")"
            rows=db.execute(query,sigs).fetchall()
            if len(rows)!=1:
                raise ValueError("Ambiguous development track")
            key,label,n,blob=rows[0]
            if key in records or len(blob)!=32*n:
                raise ValueError("Duplicate track or incomplete crop inventory")
            records[key]=dict(id=key,game="8",sequence=source["sequence"],source_track=source["source_track"],
                              label=label,frames=n,fold=folds[source["sequence"]],hashes=blob)
    finally:
        db.close()
    counts=Counter("unreadable" if r["label"]==-1 else "known" for r in records.values())
    expected={r["stratum"]:r["eligible"] for r in lock["strata"] if r["game"]=="8"}
    if counts!=expected or {r["sequence"] for r in records.values()}!=set(SEQUENCES):
        raise ValueError("Development cohort differs from the published source lock")
    return records


def selected_members(archive, records):
    groups=defaultdict(list)
    for info in archive.infolist():
        path=info.filename.split("/")
        if len(path)!=4 or path[:2]!=["test","images"] or path[2] not in records or not path[3].endswith(".jpg"):
            continue
        stem,time=path[3][:-4].rsplit("_",1)
        if stem!=path[2] or not time.isdigit():
            raise ValueError("Invalid development crop name")
        groups[stem].append((int(time),info))
    for k,r in records.items():
        rows=groups[k]
        rows.sort(key=lambda item:item[0])
        if len(rows)!=r["frames"] or len(set(t for t,_ in rows))!=len(rows):
            raise ValueError("Incomplete development crop roster")
    return groups


def quality(image):
    gray=np.asarray(image.convert("L").resize((32,48),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    mid=gray[1:-1,1:-1]
    lap=gray[2:,1:-1]+gray[:-2,1:-1]+gray[1:-1,2:]+gray[1:-1,:-2]-4*mid
    return (*image.size,float(lap.var()),float(gray.std()))


def pack(array,dtype):
    return zlib.compress(np.asarray(array,dtype=dtype).tobytes(),level=1)


def capture(args):
    import torch
    import torchvision
    from torchvision import models,transforms
    if sha(args.archive)!=ZIP_SHA["test"] or sha(args.checkpoint)!=MODEL_SHA:
        raise ValueError("Unexpected archive or frozen classifier")
    records=eligible_source(args.tracking,args.index,args.metadata)
    roster=[{k:v for k,v in r.items() if k!="hashes"} for r in sorted(records.values(),key=lambda v:int(v["id"]))]
    spec=dict(game="8",crop_zip=ZIP_SHA["test"],checkpoint=MODEL_SHA,roster_sha256=public_hash(roster),
              driver_sha256=hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
              precision="CPU float32 channels_last",torch=str(torch.__version__),torchvision=str(torchvision.__version__),
              numpy=np.__version__,pillow=PIL.__version__,batch=BATCH,threads=6,quality=QUALITY)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if ck["num_classes"]!=100 or ck["epoch"]!=15:
        raise ValueError("Unexpected checkpoint head")
    model=models.efficientnet_b0(weights=None)
    model.classifier=torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(1280,100))
    model.load_state_dict(ck["model_state_dict"],strict=True)
    model.to(memory_format=torch.channels_last).eval()
    tfm=transforms.Compose([transforms.Resize(ck["input_size"]),transforms.ToTensor(),
                            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    args.run.mkdir(parents=True,exist_ok=True)
    lock=args.run/"roster.json"
    if lock.exists():
        if json.loads(lock.read_text())!=roster:
            raise ValueError("Saved development roster differs")
    else:
        write_new(lock,roster)
    db=sqlite3.connect(args.run/"scores.sqlite")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS scores(id TEXT PRIMARY KEY, n INTEGER, frames BLOB, quality BLOB, logits BLOB)")
        value=json.dumps(spec,sort_keys=True)
        saved=db.execute("SELECT value FROM config WHERE id=1").fetchone()
        if saved and saved[0]!=value:
            raise ValueError("Incompatible saved inference")
        with db:
            db.execute("INSERT OR IGNORE INTO config VALUES(1,?)",(value,))
        done=dict(db.execute("SELECT id,n FROM scores"))
        if any(k not in records or n!=records[k]["frames"] for k,n in done.items()):
            raise ValueError("Unexpected stored inference")
        print(f"Reserved game 8: {len(records)} tracks, {sum(r['frames'] for r in roster)} frames, {len(done)} complete",flush=True)
        with ZipFile(args.archive) as z, torch.inference_mode():
            groups=selected_members(z,records)
            for k,r in sorted(records.items(),key=lambda v:int(v[0])):
                if k in done:
                    continue
                logits,features,frames=[],[],[]
                items=groups[k]
                for i in range(0,len(items),BATCH):
                    images=[]
                    for j,(frame,info) in enumerate(items[i:i+BATCH],i):
                        raw=z.read(info)
                        if hashlib.sha256(raw).digest()!=r["hashes"][32*j:32*(j+1)]:
                            raise ValueError("Unexpected crop bytes in selected track")
                        with Image.open(io.BytesIO(raw)) as image:
                            rgb=image.convert("RGB")
                            features.append(quality(rgb))
                            images.append(tfm(rgb))
                        frames.append(frame)
                    x=torch.stack(images).contiguous(memory_format=torch.channels_last)
                    logits.append(model(x).numpy())
                arr=np.concatenate(logits)
                if arr.shape!=(len(items),100) or not np.isfinite(arr).all():
                    raise ValueError("Incomplete logits")
                with db:
                    db.execute("INSERT INTO scores VALUES(?,?,?,?,?)",
                               (k,len(items),pack(frames,"<i4"),pack(features,"<f4"),pack(arr,"<f4")))
                done[k]=len(items)
                if len(done)%50==0:
                    print(f"Committed {len(done)}/{len(records)} development tracks",flush=True)
        print(f"Complete: {len(done)} tracks",flush=True)
    finally:
        db.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","checkpoint","tracking","index","metadata","run"):
        p.add_argument(arg,type=Path)
    capture(p.parse_args())
