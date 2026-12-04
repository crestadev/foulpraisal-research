"""Acquire only the official SN-Tracking test metadata needed to link jersey tracklets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

REVISION = "3777f456d908570e10b19e7354744640e77c351e"
URL = f"https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/{REVISION}/test.zip"
SIZE = 8711601474
LFS_SHA256 = "46b248735ac068abc8c0d53c7a868826fa73a9b3b633295c6957f04bb7576716"
METADATA = ("gt/gt.txt", "gameinfo.ini", "seqinfo.ini")


class ZipTail(io.BytesIO):
    """Let zipfile interpret ZIP64 offsets against the full archive."""
    def __init__(self, data, size):
        super().__init__(data)
        self.origin = size - len(data)

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= self.origin
        return super().seek(offset, whence) + self.origin

    def tell(self):
        return super().tell() + self.origin


def fetch(start, end):
    req = Request(f"{URL}?range={start}-{end}", headers={
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=60) as stream:
                expected = f"bytes {start}-{end}/{SIZE}"
                if stream.status != 206 or stream.headers.get("Content-Range") != expected:
                    raise ValueError("Server did not return the requested pinned archive range")
                data = stream.read(end-start+2)
                if len(data) != end-start+1:
                    raise OSError("Truncated range")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def unpack(info, chunk):
    if chunk[:4] != b"PK\x03\x04":
        raise ValueError("Missing ZIP local header")
    name_len, extra_len = struct.unpack_from("<HH", chunk, 26)
    if chunk[30:30+name_len].decode("utf-8") != info.filename or info.flag_bits & 1:
        raise ValueError("Unexpected ZIP member")
    offset = 30 + name_len + extra_len
    payload = chunk[offset:offset+info.compress_size]
    if info.compress_type == 8:
        payload = zlib.decompress(payload, -15)
    elif info.compress_type != 0:
        raise ValueError("Unsupported ZIP compression")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"Failed ZIP integrity check for {info.filename}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Private directory, safe to resume")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    end = SIZE - 1
    with ZipFile(ZipTail(fetch(SIZE-5_000_000, end), SIZE)) as archive:
        infos = {i.filename:i for i in archive.infolist()}
    sequences = sorted({name.split("/")[1] for name in infos if name.endswith("/gameinfo.ini")})
    if len(sequences) != 49:
        raise ValueError("Unexpected test sequence roster")

    def extract(seq):
        if not seq.startswith("SNMOT-") or not seq[6:].isdigit():
            raise ValueError("Invalid sequence name")
        members = [infos[f"test/{seq}/{name}"] for name in METADATA]
        missing = []
        for i in members:
            dest = args.output / i.filename
            if dest.exists():
                data = dest.read_bytes()
                if len(data) != i.file_size or zlib.crc32(data) != i.CRC:
                    raise ValueError(f"Existing local metadata differs at {dest}")
            else:
                missing.append(i)
        if missing:
            lo = min(i.header_offset for i in missing)
            hi = max(i.header_offset + 30 + len(i.filename) + 1024 + i.compress_size for i in missing)
            if hi-lo > 2_000_000:
                raise ValueError("Unexpected member layout in pinned release")
            block = fetch(lo, hi)
            for i in missing:
                data = unpack(i, block[i.header_offset-lo:])
                dest = args.output / i.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as stream:
                    stream.write(data)
        return {i.filename:hashlib.sha256((args.output / i.filename).read_bytes()).hexdigest() for i in members}

    with ThreadPoolExecutor(max_workers=8) as pool:
        files = {k:v for group in pool.map(extract, sequences) for k,v in group.items()}
    info = dict(revision=REVISION, archive_lfs_sha256=LFS_SHA256, archive_bytes=SIZE,
                verification="HTTPS ranges from pinned revision, ZIP member CRC/size and local SHA-256", files=files)
    manifest = args.output / "tracking-test-metadata.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != info:
            raise ValueError("Existing manifest differs")
    else:
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(info, stream, indent=2)
    print(f"Verified {len(files)} metadata members across {len(sequences)} test sequences")


if __name__ == "__main__":
    main()
