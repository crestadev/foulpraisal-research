"""Fingerprint JPEG bytes and temporal crop geometry without running a classifier."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
from zipfile import ZipFile

from PIL import Image

JERSEY_REVISION = "c33a74e58d41d9fc931810cd40aecd4adea822d6"
ZIP_SHA = {"train":"3af2f15150bac924e9c40d2d01c864ee95da581b1ff13beb3ac38dd6d67972f1",
           "test":"113e1186a4cac197193487da3f76ed85c671199a7e0330581ef7c29c7d71f1d9"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(rows):
    h = hashlib.sha256()
    for frame, width, height in sorted(rows):
        h.update(struct.pack(">III", frame, width, height))
    return h.hexdigest()


def members_by_track(z, split):
    tracks = defaultdict(list)
    for i in z.infolist():
        if not i.filename.lower().endswith(".jpg"):
            continue
        parts = i.filename.split("/")
        if len(parts) != 4 or parts[:2] != [split, "images"] or not parts[2].isdigit():
            raise ValueError(f"Unexpected JPEG path {i.filename}")
        prefix, suffix = Path(parts[3]).stem.rsplit("_", 1)
        if prefix != parts[2] or not suffix.isdigit():
            raise ValueError("Invalid crop identifier")
        tracks[prefix].append((int(suffix), i))
    for key, items in tracks.items():
        items.sort(key=lambda item:item[0])
        if len({frame for frame, _ in items}) != len(items):
            raise ValueError(f"Duplicate frame in {split}/{key}")
    return tracks


def index_archive(path, split, output):
    digest = sha(path)
    if digest != ZIP_SHA[split]:
        raise ValueError("Official jersey ZIP fingerprint mismatch")
    con = sqlite3.connect(output)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        con.execute("CREATE TABLE IF NOT EXISTS tracks (id TEXT PRIMARY KEY, label INTEGER NOT NULL, "
                    "frames INTEGER NOT NULL, geometry TEXT NOT NULL, crop_hashes BLOB NOT NULL)")
        meta = dict(con.execute("SELECT key,value FROM meta"))
        if meta and (meta.get("zip") != digest or meta.get("schema") != "1"):
            raise ValueError("Existing private index has different provenance")
        with con:
            con.executemany("INSERT OR IGNORE INTO meta VALUES (?,?)", [("zip",digest),("schema","1")])
        with ZipFile(path) as z:
            tracks = members_by_track(z, split)
            labels = json.loads(z.read(f"{split}/{split}_gt.json"))
            if set(tracks) != set(labels):
                raise ValueError("Label and crop rosters differ")
            completed = {row[0] for row in con.execute("SELECT id FROM tracks")}
            if not completed <= tracks.keys():
                raise ValueError("Unexpected tracklet in private index")
            for key, items in tracks.items():
                if key in completed:
                    continue
                label = labels[key]
                if type(label) is not int or (label != -1 and not 1 <= label <= 99):
                    raise ValueError("Unexpected official label")
                geometry, hashes = [], bytearray()
                for frame, info in items:
                    encoded = z.read(info)
                    with Image.open(io.BytesIO(encoded)) as image:
                        if image.format != "JPEG":
                            raise ValueError("Unexpected crop encoding")
                        geometry.append((frame, *image.size))
                    hashes.extend(hashlib.sha256(encoded).digest())
                with con:
                    con.execute("INSERT INTO tracks VALUES (?,?,?,?,?)",
                                (key, label, len(items), signature(geometry), hashes))
            with con:
                con.execute("INSERT OR REPLACE INTO meta VALUES ('complete',?)", (str(len(tracks)),))
        print(f"{split}: verified {len(tracks)} tracklets")
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=ZIP_SHA)
    parser.add_argument("zip", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    index_archive(a.zip, a.split, a.output)
