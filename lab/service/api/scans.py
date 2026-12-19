"""Full-match scans share the incident models and the Lab's serial worker."""
from __future__ import annotations

import csv
import subprocess
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .. import foul, spotting
from ..pipeline.movement import video_timeline
from . import incidents
from .store import sha256_file, write_json

STAGES = ["verify_source", "timeline", "load_v7c", "scan_windows", "select_peaks"]
EXPORTS = {"windows": "windows.csv", "candidates": "candidates.csv"}


class Scan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    video_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    title: str = Field(default="", max_length=80)


def check_video(meta):
    if not meta.get("authorisation_acknowledged") or meta["source_kind"] not in ("user_upload", "synthetic_demo"):
        raise PermissionError("This video lacks authorisation for processing.")
    if meta["frames"] < foul.FRAMES:
        raise ValueError("A scan requires at least 16 frames.")


def write_table(path, rows):
    fields = ["index", "segment", "start", "end", "start_s", "end_s", "time_s", "foul_score", "foul_votes",
              "baseline", "lift", "reason", "rank"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*fields, *(f"seed_{seed}" for seed in foul.reference().SEEDS)])
        for row in rows:
            writer.writerow([*(row[field] for field in fields), *(head["score"] for head in row["heads"])])


def scan_recording(store, video_id, control):
    """Same prediction path for interactive scans and held-out matches. Never receives reference labels."""
    meta = store.video_meta(video_id)
    check_video(meta)
    synthetic = meta["source_kind"] == "synthetic_demo"
    path = store.video_path(video_id)
    control.report("verify_source", 0, 1)
    if not path.is_file() or sha256_file(path, check=control.check) != meta["sha256"]:
        raise ValueError("The match file is missing or changed since upload.")
    control.report("verify_source", 1, 1)
    control.report("timeline", 0, meta["frames"])
    timeline = video_timeline(path, control)
    if timeline.n != meta["frames"]:
        raise ValueError(f"Decoded {timeline.n} of {meta['frames']} reported frames. Check the video before rescanning.")
    windows, coverage = spotting.plan(timeline)
    control.check()
    control.report("load_v7c", 0, 1)
    model = incidents.model_for(*foul.locations())
    control.report("load_v7c", 1, 1)
    control.check()
    spotting.score_windows(model, path, windows, control)
    control.report("select_peaks", 0, 1)
    indices = spotting.select_peaks(windows, synthetic)
    return dict(video_id=video_id, sha256=meta["sha256"], synthetic=synthetic, provenance=model.provenance,
                rule=spotting.RULE, coverage=coverage, windows=windows, candidate_indices=indices)


def run_scan(mgr, job, control):
    started = time.perf_counter()
    directory = mgr.store.jobs / job["id"]
    scan = scan_recording(mgr.store, job["video_id"], control)
    windows, indices = scan["windows"], scan["candidate_indices"]
    write_table(directory / EXPORTS["windows"], windows)
    write_table(directory / EXPORTS["candidates"], (windows[i] for i in indices))
    control.check()
    result = dict(schema="foulpraisal-scan/1", scan_id=job["id"], **scan,
                  title=job["config"]["title"], elapsed_s=time.perf_counter() - started,
                  notice="Synthetic check only. No candidates." if scan["synthetic"] else
                  "Experimental single-view proposals. Times are window centres in the recording. Review footage for every call.")
    write_json(directory / "scan.json", result)
    control.report("select_peaks", 1, 1)


def preview(source, directory, row):
    """Render just this play with context. No full-match proxy, audio, or permanent clip copies."""
    import imageio_ffmpeg
    start = max(0.0, row["start_s"] - 2)
    duration = row["end_s"] + 2 - start
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "review.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-ss", str(start),
                        "-i", str(source), "-t", str(duration), "-map", "0:v:0", "-an",
                        "-vf", "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2",
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                       check=True, timeout=60, capture_output=True)
        return path.read_bytes()
