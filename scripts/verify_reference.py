"""Verify the accepted prediction files and their sealed private recovery copy."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "experiments/validation-replay-001.lock.json"


def verify(run: Path, archive: Path, lock: dict) -> None:
    expected = lock["files"]
    outputs = {"incidents.csv", "summary.json", "feature_hashes.json"}
    if {p.name for p in run.iterdir()} != outputs:
        raise ValueError("Unexpected contents of accepted run directory")
    for name in outputs:
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Reference file changed: {name}")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != lock["archive_sha256"]:
        raise ValueError("Sealed archive digest mismatch")
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError("Unexpected sealed file inventory")
        for name, fingerprint in expected.items():
            if hashlib.sha256(z.read(name)).hexdigest() != fingerprint:
                raise ValueError(f"Sealed file changed: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    runs = parser.parse_args().runs
    lock = json.loads(LOCK.read_text())
    verify(runs / lock["run_id"], runs / "sealed" / (lock["archive_sha256"] + ".zip"), lock)
    print("Verified validation-replay-001 and its private recovery archive.")
