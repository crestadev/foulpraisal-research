"""Reproject saved tracks into a new Lab analysis. Run before starting the Lab."""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

from service.api.jobs import pipeline_config, report_metadata
from service.api.store import Store, load_settings, new_id, now, read_json, sha256_file, write_json
from service.pipeline import export, run


def recalibrated_copy(store, source_id, payloads):
    source = store.job_dir(source_id)
    original = read_json(source / "job.json", {})
    if original.get("type") != "analysis" or original.get("status") != "succeeded":
        raise ValueError("Choose a completed analysis.")
    video = store.video_meta(original["video_id"])
    old = source / "out"
    manifest = read_json(old / "manifest.json", {})
    if (not video.get("authorisation_acknowledged") or video["sha256"] != manifest.get("input", {}).get("sha256")
            or sha256_file(store.video_path(video["id"])) != video["sha256"]):
        raise ValueError("Missing permission or changed recording.")
    expected = read_json(old / "checksums.json", {})
    started, clock = now(), time.perf_counter()
    new = new_id()
    with tempfile.TemporaryDirectory(dir=store.jobs) as temp:
        folder = Path(temp) / new
        out = folder / "out"
        (out / "raw").mkdir(parents=True)
        for name in ("manifest.json", "raw/frames.jsonl", "raw/teams.json", "raw/camera_segments.json", "raw/jersey.json"):
            if name == "raw/jersey.json" and name not in expected and not original["config"].get("jersey"):
                continue
            if name not in expected or not (old / name).is_file():
                raise ValueError(f"Missing source file or checksum for {name}.")
            shutil.copyfile(old / name, out / name)
            if sha256_file(out / name) != expected[name]:
                raise ValueError(f"Source integrity check failed for {name}.")
        shot_ids = {str(s["id"]) for s in read_json(out / "raw/camera_segments.json")}
        if not isinstance(payloads, dict) or not payloads or not set(payloads).issubset(shot_ids):
            raise ValueError("Supply calibrations keyed by an existing camera shot ID.")
        config = dict(original["config"], annotate=False)
        write_json(folder / "calibrations.json", payloads)
        result = run.reanalyse(out, payloads, pipeline_config(config), report_meta=report_metadata(payloads))
        segments = result["calibration"]["segments"]
        if not segments or any(s["status"] != "calibrated" for s in segments.values()):
            raise ValueError("Cannot use the supplied calibration.")
        manifest = read_json(out / "manifest.json")
        manifest["recalibration"] = dict(source_job=source_id, source_processing=manifest["processing"],
                                         reused=["timeline", "camera", "tracks", "teams"] + (["jersey"] if config.get("jersey") else []),
                                         source_checksums_sha256=sha256_file(old / "checksums.json"))
        manifest["processing"] = dict(total_seconds=round(time.perf_counter() - clock, 3), models_run=False)
        write_json(out / "manifest.json", manifest)
        export.write_manifest_hashes(out)
        record = dict(id=new, type="analysis", video_id=video["id"], derived_from=source_id, parent_job=None,
                      retry_of=None, status="succeeded", config=config, created=started, started=started, finished=now(),
                      error=None, cancel_requested=False, attempt=1,
                      stages=dict(timeline="skipped", detect_and_track="skipped", jersey="skipped",
                                  analytics="done", export="done", annotate="skipped"),
                      progress=dict(stage="export", done=1, total=1, fraction=1.0))
        write_json(folder / "job.json", record)
        folder.rename(store.jobs / new)
    return new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_id")
    parser.add_argument("calibrations", type=Path)
    args = parser.parse_args()
    print(recalibrated_copy(Store(load_settings()), args.analysis_id, read_json(args.calibrations)))
