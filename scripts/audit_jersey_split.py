"""Look for byte-identical JPEGs across the original known-number train holdout."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .replay_jersey import ZIP_HASH, sha, split_ids
else:
    from replay_jersey import ZIP_HASH, sha, split_ids


def cross_split_duplicates(archive: ZipFile, directory_split: dict[str, str]) -> dict:
    # CRC and size select candidates cheaply. Only SHA-256-confirmed bytes count.
    seen = defaultdict(list)
    labels = {"train", "validation"}
    if set(directory_split.values()) != labels:
        raise ValueError("Both train and validation must be present")
    counts = dict.fromkeys(sorted(labels), 0)
    for info in archive.infolist():
        parts = info.filename.split("/")
        if len(parts) != 4 or parts[:2] != ["train", "images"] or not parts[3].endswith(".jpg"):
            continue
        side = directory_split.get(parts[2])
        if side:
            counts[side] += 1
            seen[(info.file_size, info.CRC)].append((side, info))
    matching = []
    for candidates in seen.values():
        if {side for side, _ in candidates} != labels:
            continue
        by_hash = defaultdict(list)
        for side, info in candidates:
            by_hash[hashlib.sha256(archive.read(info)).digest()].append(side)
        matching.extend(sides for sides in by_hash.values() if set(sides) == labels)
    return dict(crops_scanned=counts, shared_jpeg_hashes=len(matching),
                matching_files={s:sum(group.count(s) for group in matching) for s in counts})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("new_output", type=Path)
    args = parser.parse_args()
    if sha(args.zip) != ZIP_HASH:
        raise ValueError("Unexpected ZIP fingerprint")
    with ZipFile(args.zip) as archive:
        gt = json.loads(archive.read("train/train_gt.json"))
        val = set(split_ids(gt))
        split = {key:"validation" if key in val else "train" for key in gt if gt[key] != -1}
        result = cross_split_duplicates(archive, split)
    result.update(zip_sha256=ZIP_HASH, validation_tracklets=len(val), training_tracklets=len(split)-len(val))
    args.new_output.parent.mkdir(exist_ok=True, parents=True)
    with args.new_output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
