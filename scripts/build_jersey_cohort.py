"""Join anonymous jersey folders to source matches and seal a blinded study roster."""
import argparse
from collections import Counter, defaultdict
import configparser
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

if __package__:
    from .index_jersey_archive import JERSEY_REVISION, ZIP_SHA, sha, signature
else:
    from index_jersey_archive import JERSEY_REVISION, ZIP_SHA, sha, signature

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/jersey-independent-001/protocol.json"
TRACKING_REV = "3777f456d908570e10b19e7354744640e77c351e"


def order(seed, *parts):
    return hashlib.sha256("|".join((seed, *map(str, parts))).encode()).hexdigest()


def ini(path):
    c = configparser.ConfigParser(interpolation=None)
    with path.open(encoding="utf-8-sig") as stream:
        c.read_file(stream)
    return c["Sequence"]


def source_tracks(root, split):
    tracks, digests, discarded = [], {}, 0
    for seq in sorted(root.glob("SNMOT-*")):
        if not seq.is_dir():
            continue
        g, s, mot = seq/"gameinfo.ini", seq/"seqinfo.ini", seq/"gt/gt.txt"
        gi, si = ini(g), ini(s)
        if gi["name"] != seq.name or si["name"] != seq.name:
            raise ValueError(f"Sequence metadata mismatch at {seq}")
        for file in (g,s,mot):
            digests[f"{split}/{seq.name}/{file.relative_to(seq).as_posix()}"] = sha(file)
        boxes = defaultdict(list)
        W, H = si.getint("imWidth"), si.getint("imHeight")
        with mot.open(newline="") as stream:
            for record in csv.reader(stream):
                frame, track, x, y, w, h = (int(v) for v in record[:6])
                cw = min(W,x+w)-max(0,x)
                ch = min(H,y+h)-max(0,y)
                if min(w,h,cw,ch) <= 0:
                    discarded += 1
                    continue
                boxes[track].append((frame,w,h,cw,ch))
        for track, rr in boxes.items():
            if len({r[0] for r in rr}) != len(rr):
                raise ValueError(f"Repeated frame for {seq.name}/{track}")
            raw = signature((t,w,h) for t,w,h,_,_ in rr)
            clipped = signature((t,cw,ch) for t,_,_,cw,ch in rr)
            role = gi[f"trackletID_{track}"].split(";")[0].strip().lower()
            tracks.append(dict(split=split, game=gi["gameID"], sequence=seq.name, source_track=track,
                               fps=si.getint("frameRate"), role=role, signatures={raw,clipped}))
    return tracks, digests, discarded


def resolve(signature_value, split, index):
    choices = index.get(signature_value, [])
    if len(choices) != 1 or choices[0]["split"] != split:
        raise ValueError(f"Ambiguous or missing source trajectory in {split}: {len(choices)} matches")
    return choices[0]


def hashes(blob):
    return (blob[i:i+32] for i in range(0,len(blob),32))


def public_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def write_new(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def build(args):
    cfg = json.loads(PROTOCOL.read_text())
    seed = cfg["split_seed"]
    sources, digests, zero = [], {}, {}
    for split, root in [("train",args.tracking_train), ("test",args.tracking_test)]:
        rows, sums, zero[split] = source_tracks(root,split)
        sources += rows
        digests.update(sums)
    if public_hash(digests) != "10c3636fa2edd2f235ae458916e0bd6b23d32d8b10d2152ab623b12daa75e7e6":
        raise ValueError("Tracking source metadata differs from the verified official releases")
    lookup = defaultdict(list)
    for s in sources:
        for sig in s["signatures"]:
            lookup[sig].append(s)
    exposure = {s["game"] for s in sources if s["split"] == "train"}
    new_games = sorted({s["game"] for s in sources if s["split"] == "test"} - exposure,
                       key=lambda g:order(seed,"game",g))
    if len(new_games) < 2:
        raise ValueError("Insufficient independent matches for development and evaluation")
    development, evaluation = new_games[0], new_games[1:]
    records, linked = [], set()
    seen = {key:set() for key in ("exposed","development","evaluation")}
    per_split = {}
    for split, db in [("train",args.train_index),("test",args.test_index)]:
        con = sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
        try:
            meta = dict(con.execute("SELECT key,value FROM meta"))
            if meta.get("zip") != ZIP_SHA[split] or int(meta.get("complete",-1)) != con.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]:
                raise ValueError(f"Incomplete or incorrect {split} index")
            per_split[split] = dict(tracklets=0, crops=0)
            for key, label, n, sig, blob in con.execute("SELECT id,label,frames,geometry,crop_hashes FROM tracks ORDER BY id"):
                source = resolve(sig,split,lookup)
                identity = (split,source["sequence"],source["source_track"])
                if identity in linked or len(blob) != n*32:
                    raise ValueError("Non-bijective link or incomplete crop hashes")
                linked.add(identity)
                game = source["game"]
                group = "exposed" if game in exposure else ("development" if game==development else "evaluation")
                seen[group].update(hashes(blob))
                per_split[split]["tracklets"] += 1
                per_split[split]["crops"] += n
                if split == "test":
                    row = {k:v for k,v in source.items() if k not in ("signatures","split")}
                    records.append(row | dict(id=key,label=label,frames=n,group=group,blob=blob))
        finally:
            con.close()
    if len(linked) != len(sources):
        raise ValueError("Tracking source directories and jersey rosters do not cover the same tracks")
    collisions = {group:set().union(*(s for k,s in seen.items() if k!=group)) & seen[group] for group in seen}
    eligible = defaultdict(list)
    excluded, role_counts, quarantine = Counter(), Counter(), Counter()
    for row in records:
        game,role,label,group = (row[k] for k in ("game","role","label","group"))
        role_counts[role] += 1
        row["stratum"] = "unreadable" if label==-1 else "known"
        if group == "exposed":
            excluded["exposed_game"] += 1
        elif role.split()[0] not in {"player","goalkeeper","goalkeepers"}:
            excluded["other_role"] += 1
        elif any(h in collisions[group] for h in hashes(row["blob"])):
            excluded["cross_partition_crop"] += 1
            quarantine[group] += 1
        else:
            eligible[game,row["stratum"]].append(row)
    counts, roster, truth = [], [], []
    for game in new_games:
        for stratum in ("known","unreadable"):
            rows = sorted(eligible[game,stratum],
                          key=lambda r:order(seed,"track",game,r["sequence"],r["source_track"]))
            selected = [] if game==development else rows[:cfg["sample_per_game"][stratum]]
            if game in evaluation and not selected:
                raise ValueError(f"Missing evaluation stratum in game {game}")
            counts.append(dict(game=game,stratum=stratum,eligible=len(rows),enrolled=len(selected)))
            for i,r in enumerate(selected):
                roster.append({k:r[k] for k in ("id","game","sequence","source_track","frames","fps")}
                              | dict(timing_panel=i<cfg["timing_per_game"][stratum]))
                truth.append(dict(id=r["id"], label=r["label"], game=game, stratum=stratum))
    roster.sort(key=lambda r:order(seed,"run",r["id"]))
    truth.sort(key=lambda r:r["id"])
    audit = dict(study=cfg["id"], jersey_revision=JERSEY_REVISION, archive_sha256=ZIP_SHA,
                 tracking_revision=TRACKING_REV, tracking_metadata_sha256=public_hash(digests),
                 protocol_content_sha256=public_hash(cfg), matches=dict(exposed=sorted(exposure),
                 development=[development],evaluation=evaluation), linkage=per_split, omitted_empty_boxes=zero,
                 test_roles=dict(role_counts), exclusions=dict(excluded), quarantined_eligible_by_partition=dict(quarantine),
                 shared_distinct_crop_hashes={f"{a}/{b}":len(seen[a]&seen[b]) for a,b in
                                             [("exposed","development"),("exposed","evaluation"),("development","evaluation")]},
                 strata=counts, evaluation_tracklets=len(roster), timing_panel=sum(r["timing_panel"] for r in roster),
                 roster_sha256=public_hash(roster), labels_sha256=public_hash(truth))
    args.output.mkdir(parents=True,exist_ok=False)
    write_new(args.output/"roster.json",roster)
    write_new(args.output/"labels.json",truth)
    write_new(args.output/"metadata-hashes.json",digests)
    write_new(args.output/"cohort.json",audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train_index","test_index","tracking_train","tracking_test","output"):
        parser.add_argument(name,type=Path)
    build(parser.parse_args())
