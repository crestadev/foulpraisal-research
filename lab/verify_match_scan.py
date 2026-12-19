"""Optional 90-minute engineering check. Only generated frames enter the local worker."""
import csv
import math
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from service import foul
from service.api.jobs import JobManager
from service.api.store import Settings, Store, new_id, now, probe_video, read_json, sha256_file, write_json


def main():
    status = foul.availability()
    if not status["available"]:
        raise RuntimeError(" ".join(status["issues"]))
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Settings(Path(tmp), 500, "127.0.0.1", 8765))
        vid = new_id()
        source = store.videos / vid / "source.avi"
        source.parent.mkdir()
        fps, count = 25, 90 * 60 * 25
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
        if not writer.isOpened():
            raise RuntimeError("MJPEG writer unavailable")
        try:
            for i in range(count):
                image = np.full((48, 64, 3), (50, 105, 45), dtype=np.uint8)
                cv2.circle(image, (i % 64, 24), 4, (240, 240, 240), -1)
                writer.write(image)
        finally:
            writer.release()
        meta = dict(id=vid, name=source.name, ext=".avi", created=now(), size_bytes=source.stat().st_size,
                    sha256=sha256_file(source), authorisation_acknowledged=True, source_kind="synthetic_demo", **probe_video(source))
        write_json(source.parent / "meta.json", meta)
        manager = JobManager(store)
        job = manager.submit("foul_scan", vid, dict(title="Generated duration check"))
        while job["status"] in ("queued", "running"):
            print(job["status"], job["progress"], flush=True)
            time.sleep(10)
        manager.queue.join()
        if job["status"] != "succeeded":
            raise RuntimeError(job["error"])
        directory = store.job_dir(job["id"])
        record = read_json(directory / "scan.json")
        windows = record["windows"]
        with (directory / "windows.csv").open(encoding="utf-8") as stream:
            exported = sum(1 for _ in csv.DictReader(stream))
        if not (record["synthetic"] and not record["candidate_indices"] and len(windows) == exported == 3599
                and record["coverage"]["covered_frames"] == count and windows[0]["start"] == 0 and windows[-1]["end"] == count - 1
                and all(len(w["heads"]) == 4 and math.isfinite(w["foul_score"]) and w["rank"] is None for w in windows)):
            raise AssertionError("Duration, export, scoring or demo guard check failed")
        print("PASS", record["coverage"], exported, "windows", record["provenance"]["backbone_device"],
              round(record["elapsed_s"], 2), "seconds")


if __name__ == "__main__":
    main()
