"""Single-worker job queue (one job at a time, so one GPU), with progress, cancellation and retry."""
from __future__ import annotations

import logging
import queue
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from ..jersey import inference as jr
from ..jersey.comparison import compare_budget, primary_budget
from ..pipeline import export, geometry, pan, run, stages, touchline
from ..pipeline import movement as mv
from . import evaluations, incidents, scans
from .store import calibration_hash, now, new_id, read_json, sha256_file, write_json

STAGES = ["timeline", "detect_and_track", "jersey", "analytics", "export", "annotate"]
TERMINAL = {"succeeded", "failed", "cancelled"}
_models = {}
_models_lock = threading.Lock()


def cached(key, factory):
    with _models_lock:
        if key not in _models:
            _models[key] = factory()
        return _models[key]


def reader_for(choice):
    spec = jr.select_model(choice["recipe"], choice.get("fold"))
    return cached(("jersey", spec.label), lambda: jr.JerseyReader(jr.JerseyModel(spec)))


DEFAULT_LAYERS = ("boxes", "ids", "teams", "jersey", "camera", "motion")


def job_videos(job):
    if job["type"] == "foul_evaluation":
        return {m["video_id"] for m in job["config"]["matches"]}
    if job["type"] == "foul":
        return {v["video_id"] for v in job["config"]["views"]}
    return {job["video_id"]}


def pipeline_config(cfg):
    jersey = cfg.get("jersey") or {}
    return run.PipelineConfig(
        visible_digits=bool(jersey and cfg.get("visible_digits")),
        player_conf=cfg.get("player_conf", 0.40), referee_conf=cfg.get("referee_conf", 0.40), ball_conf=cfg.get("ball_conf", 0.12),
        tracker_w_iou=cfg.get("tracker_w_iou", 0.5), tracker_w_app=cfg.get("tracker_w_app", 0.5), tracker_app_thresh=cfg.get("tracker_app_thresh", 0.5),
        jersey_arms=tuple(jersey.get("arms", (1, 5, 25))), jersey_full=bool(jersey.get("full")), annotate=bool(cfg.get("annotate", True)),
        layers=tuple(cfg.get("layers", DEFAULT_LAYERS)))


class JobManager:
    def __init__(self, store):
        self.store, self.jobs, self.controls = store, {}, {}
        self.queue = queue.Queue()
        self.lock = threading.RLock()
        for d in store.jobs.iterdir():
            job = read_json(d / "job.json")
            if job:
                if job["status"] in ("queued", "running"):
                    job.update(status="failed", error="The service restarted before this job finished.", finished=now())
                    write_json(d / "job.json", job)
                self.jobs[job["id"]] = job
        threading.Thread(target=self._loop, daemon=True, name="job-worker").start()

    # state
    def _save(self, job):
        write_json(self.store.jobs / job["id"] / "job.json", job)

    def get(self, job_id):
        return self.jobs[job_id]

    def list(self):
        return sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)

    def busy(self, job_id):
        return any(j["status"] in ("queued", "running") and (j["id"] == job_id or j.get("parent_job") == job_id) for j in self.jobs.values())

    def remove_jobs_of(self, video_id):
        """Forget and delete every finished job of a video. The caller has checked that none is queued or running."""
        with self.lock:
            ids = [j["id"] for j in self.jobs.values() if video_id in job_videos(j)]
            for job_id in ids:
                del self.jobs[job_id]
                shutil.rmtree(self.store.jobs / job_id, ignore_errors=True)
        return ids

    def submit(self, kind, video_id, config, parent_job=None, retry_of=None, calibrations=None, pre_calibration=None, cohort=None,
               refinement=None):
        job_id = new_id()
        d = self.store.jobs / job_id
        d.mkdir(parents=True)
        if calibrations:
            write_json(d / "calibrations.json", calibrations)
        if pre_calibration:
            write_json(d / "pre_calibration.json", pre_calibration)
        if cohort is not None:
            write_json(d / "cohort.json", cohort.model_dump())
        stages = {"foul": incidents.STAGES, "foul_scan": scans.STAGES, "foul_evaluation": evaluations.STAGES}.get(kind, STAGES)
        job = dict(id=job_id, type=kind, video_id=video_id, parent_job=parent_job, retry_of=retry_of, status="queued", config=config, created=now(),
                   started=None, finished=None, error=None, cancel_requested=False,
                   stages={s: "pending" for s in stages}, progress=dict(stage=None, done=0, total=0, fraction=0.0), attempt=1)
        if kind == "analysis" and parent_job:
            job.update(derived_from=parent_job, refinement=refinement or geometry.METHOD)
            job["stages"].update(timeline="skipped", detect_and_track="skipped", jersey="skipped")
        with self.lock:
            self.jobs[job_id] = job
            self._save(job)
        self.queue.put(job_id)
        return job

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs[job_id]
            if job["status"] in TERMINAL:
                return job
            job["cancel_requested"] = True
            control = self.controls.get(job_id)
            if control:
                control.cancel_event.set()
            elif job["status"] == "queued":
                job.update(status="cancelled", finished=now())
            self._save(job)
            return job

    def retry(self, job_id):
        old = self.jobs[job_id]
        if old["status"] not in ("failed", "cancelled"):
            raise ValueError("Only failed or cancelled jobs can be retried")
        cohort = None
        if old["type"] == "foul_evaluation":
            cohort = evaluations.locked_cohort(self.store, old)
            evaluations.check_sources(self, cohort, retry=old)
        calibrations = read_json(self.store.jobs / job_id / "calibrations.json")
        new = self.submit(old["type"], old["video_id"], old["config"], old.get("parent_job"), retry_of=job_id,
                          calibrations=calibrations, cohort=cohort, refinement=old.get("refinement"),
                          pre_calibration=read_json(self.store.videos / old["video_id"] / "calibration.json") if old["type"] == "analysis" else None)
        new["attempt"] = old.get("attempt", 1) + 1
        self._save(new)
        return new

    # worker
    def _progress(self, job):
        last = [0.0]
        stages = list(job["stages"])

        def on_progress(stage, done, total):
            if stage not in stages:
                return
            if job["progress"]["stage"] != stage:
                for s in stages[:stages.index(stage)]:
                    if job["stages"][s] in ("running", "pending") and not (s == "jersey" and not (job["config"].get("jersey"))) \
                            and not (s == "annotate"):
                        job["stages"][s] = "done"
                job["stages"][stage] = "running"
            job["progress"] = dict(stage=stage, done=int(done), total=int(total), fraction=float(done / total) if total else 0.0)
            if time.time() - last[0] > 0.5:
                last[0] = time.time()
                self._save(job)
        return on_progress

    def _loop(self):
        while True:
            job_id = self.queue.get()
            try:
                self._run_one(job_id)
            except Exception:
                logging.exception("Could not finish saving job %s", job_id)
            finally:
                self.queue.task_done()

    def _run_one(self, job_id):
        # Cancellation can leave an ID in the FIFO even after the video has been deleted.
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or job["status"] != "queued":
                return
            control = run.Control(self._progress(job))
            self.controls[job_id] = control
            job.update(status="running", started=now())
        status, error = "succeeded", None
        try:
            self._save(job)
            {"analysis": run_analysis, "experiment": run_experiment, "annotate": run_annotate,
             "foul": incidents.run_foul, "foul_scan": scans.run_scan,
             "foul_evaluation": evaluations.run_evaluation}[job["type"]](self, job, control)
        except run.Cancelled:
            status = "cancelled"
        except Exception as e:
            status, error = "failed", f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                if job["type"] in ("foul", "foul_scan", "foul_evaluation") and job["cancel_requested"]:
                    status, error = "cancelled", None
                for s in job["stages"]:
                    if status == "succeeded" and job["stages"][s] in ("running", "pending"):
                        job["stages"][s] = "done" if self._expected(job, s) else "skipped"
                    elif job["stages"][s] == "running":
                        job["stages"][s] = status
                if status == "succeeded":
                    job["progress"]["fraction"] = 1.0
                self.controls.pop(job_id, None)
                job.update(status=status, error=error, finished=now())
                self._save(job)

    @staticmethod
    def _expected(job, stage):
        if job["type"] == "experiment":
            return stage == "jersey"
        if job["type"] == "annotate":
            return stage == "annotate"
        return not (stage == "jersey" and not job["config"].get("jersey")) and not (stage == "annotate" and not job["config"].get("annotate", True))


# ------------------------------------------------------------------ runners
def _context(out):
    raw = run.load_raw(out / "raw")
    manifest = read_json(out / "manifest.json")
    timeline = mv.Timeline.from_timestamps(np.array(manifest["timeline"]["t"]))
    jersey = read_json(out / "raw" / "jersey.json")
    return raw, timeline, jersey, read_json(out / "report.json")


def build_detector(cfg, store, video_id):
    meta = store.video_meta(video_id)
    if cfg.get("detector", "yolo26") == "scripted_synthetic":
        if meta["source_kind"] != "synthetic_demo":
            raise ValueError("Scripted detections exist only for synthetic demonstration videos")
        from ..demo import synthetic
        return synthetic.scripted_detector_from(store.video_dir(video_id))
    return cached("yolo", stages.YoloDetector)


def report_metadata(payloads):
    return dict(calibration_hash=calibration_hash(payloads), revision=new_id(), generated=now())


def overlay_metadata(report_meta, layers):
    return dict(calibration_hash=report_meta["calibration_hash"], report_revision=report_meta["revision"],
                layers=list(layers), layout="track-relative-2", generated=now())


def copy_verified_inputs(store, original, out, check=None):
    """Copy only checked source records into a new analysis. Do not reuse old measured outputs."""
    if original.get("type") != "analysis" or original.get("status") != "succeeded":
        raise ValueError("Choose a completed analysis.")
    old = store.job_dir(original["id"]) / "out"
    video = store.video_meta(original["video_id"])
    source = store.video_path(video["id"])
    manifest = read_json(old / "manifest.json", {})
    if (not video.get("authorisation_acknowledged") or video["sha256"] != manifest.get("input", {}).get("sha256")
            or sha256_file(source, check) != video["sha256"]):
        raise ValueError("Missing permission or changed recording.")
    expected = read_json(old / "checksums.json", {})
    (out / "raw").mkdir(parents=True)
    names = ["manifest.json", "raw/frames.jsonl", "raw/teams.json", "raw/camera_segments.json"]
    if original["config"].get("jersey") or "raw/jersey.json" in expected:
        names.append("raw/jersey.json")
    if original.get("refinement") == geometry.METHOD or "raw/geometry.json" in expected:
        names.append("raw/geometry.json")
    if original.get("refinement") in (pan.METHOD, touchline.METHOD) or "raw/pan.json" in expected:
        names.append("raw/pan.json")
    if original.get("refinement") == touchline.METHOD or "raw/touchline.json" in expected:
        names.append("raw/touchline.json")
    for name in names:
        if name not in expected or not (old / name).is_file():
            raise ValueError(f"Missing source file or checksum for {name}.")
        shutil.copyfile(old / name, out / name)
        if sha256_file(out / name, check) != expected[name]:
            raise ValueError(f"Source integrity check failed for {name}.")
    return source


def run_geometry(mgr, job, control):
    """Check line and boot evidence on a separate copy, keeping the existing IDs and reader choices."""
    store = mgr.store
    folder = store.job_dir(job["id"])
    parent = mgr.get(job["parent_job"])
    source_dir = store.job_dir(parent["id"])
    payloads = read_json(folder / "calibrations.json")
    if parent["video_id"] != job["video_id"] or not payloads:
        raise ValueError("Choose a calibrated analysis from this recording.")
    started = time.perf_counter()
    cfg = pipeline_config(job["config"])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp) / "out"
        video = copy_verified_inputs(store, parent, out, control.check)
        method = job["refinement"]
        stage, record = {geometry.METHOD: ("geometry", "refinement"),
                         pan.METHOD: ("pan", "pan_correction"),
                         touchline.METHOD: ("touchline", "touchline_correction")}[method]
        has_geometry = (out / "raw/geometry.json").exists()
        has_pan = (out / "raw/pan.json").exists()
        if ((out / "raw/touchline.json").exists() or has_pan != (method == touchline.METHOD)
                or (has_geometry and method == geometry.METHOD)):
            raise ValueError("Choose the source analysis to avoid repeating a correction.")
        control.report("analytics", 0, 1)
        if method in (pan.METHOD, touchline.METHOD):
            adjusted = payloads
            times = read_json(out / "manifest.json")["timeline"]["t"]
            measure = touchline.measure if method == touchline.METHOD else pan.measure
            evidence = measure(video, out / "raw", payloads, times, control)
            write_json(out / "raw" / f"{stage}.json", evidence)
        else:
            adjusted, evidence = geometry.refine_frames(video, out / "raw", payloads, control)
            evidence["source_calibration_hash"] = calibration_hash(payloads)
            evidence["refined_calibration_hash"] = calibration_hash(adjusted)
            write_json(out / "raw/geometry.json", evidence)
        meta = report_metadata(adjusted)
        control.check()
        control.report("export", 0, 1)
        result = run.reanalyse(out, adjusted, cfg, report_meta=meta)
        if not result["has_movement_data"]:
            raise ValueError("No measurable runs remained after refinement.")
        if cfg.annotate:
            records, timeline, jersey, report = _context(out)
            export.annotated_video(video, out, records, timeline, jersey, report, cfg.layers, control,
                                   run.build_calibrations(adjusted, records.camera)[0])
            write_json(out / "annotated_meta.json", overlay_metadata(meta, cfg.layers))
        manifest = read_json(out / "manifest.json")
        manifest["stages"][stage] = method
        reused = ["timeline", "camera", "tracks", "teams"]
        if job["config"].get("jersey"):
            reused.append("jersey")
        if method != geometry.METHOD:
            reused.append("calibration")
            if has_geometry:
                reused.append("geometry")
            if has_pan:
                reused.append("pan")
        manifest[record] = dict(
            source_job=parent["id"], source_processing=manifest["processing"],
            source_checksums_sha256=sha256_file(source_dir / "out/checksums.json"), reused=reused)
        manifest["processing"] = dict(total_seconds=round(time.perf_counter()-started, 3), models_run=False)
        write_json(out / "manifest.json", manifest)
        export.write_manifest_hashes(out)
        control.check()
        write_json(folder / "source_calibrations.json", payloads)
        write_json(folder / "calibrations.json", adjusted)
        out.rename(folder / "out")


def run_analysis(mgr, job, control):
    if job.get("refinement"):
        return run_geometry(mgr, job, control)
    store, d = mgr.store, mgr.store.jobs / job["id"]
    meta = store.video_meta(job["video_id"])
    if meta["source_kind"] == "user_upload" and not meta.get("authorisation_acknowledged"):
        raise PermissionError("Processing requires the authorisation acknowledgement made at upload")
    out = d / "out"
    shutil.rmtree(out, ignore_errors=True)
    job["stages"]["timeline"] = "running"
    cfg = job["config"]
    detector = build_detector(cfg, store, job["video_id"])
    embedder = None if cfg.get("scripted_tracks") else cached("reid", stages.ReidEmbedder)
    reader = reader_for(cfg["jersey"]) if cfg.get("jersey") else None
    payloads = read_json(d / "calibrations.json") or None
    pre = read_json(d / "pre_calibration.json")
    config = pipeline_config(cfg)
    try:
        result = run.run_pipeline(store.video_path(job["video_id"]), out, detector, embedder, config, reader, payloads,
                                  control=control, pre_calibration=pre, defer_checksums=True)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    if pre:   # kept as its shot's saved calibration only where the analysis could use it
        status = result["report"]["calibration"]["segments"]
        payloads = {k: v for k, v in result["calibrations"].items() if v is not pre or status[k]["status"] == "calibrated"} or None
        if payloads:
            write_json(d / "calibrations.json", payloads)
    meta = report_metadata(payloads)
    write_json(out / "report_meta.json", meta)
    if config.annotate:
        write_json(out / "annotated_meta.json", overlay_metadata(meta, config.layers))
    export.write_manifest_hashes(out)


def run_annotate(mgr, job, control):
    store = mgr.store
    parent = job["parent_job"]
    out = store.jobs / parent / "out"
    payloads = read_json(store.jobs / parent / "calibrations.json")
    meta = read_json(out / "report_meta.json") or {}
    if meta.get("calibration_hash") != calibration_hash(payloads):
        raise ValueError("Reanalyse the current calibration before redrawing the video")
    raw, timeline, jersey, report = _context(out)
    layers = tuple(job["config"].get("layers", DEFAULT_LAYERS))
    video = store.video_path(mgr.jobs[parent]["video_id"])
    with export.revision(out) as stage:
        export.annotated_video(video, out, raw, timeline, jersey, report, layers, control,
                               run.build_calibrations(payloads, raw.camera)[0], target_dir=stage)
        control.check()
        if not meta.get("revision"):  # Reports saved before revision tracking.
            meta["revision"] = new_id()
            write_json(stage / "report_meta.json", meta)
        write_json(stage / "annotated_meta.json", overlay_metadata(meta, layers))


def run_experiment(mgr, job, control):
    store = mgr.store
    parent = mgr.jobs[job["parent_job"]]
    out = store.jobs / parent["id"] / "out"
    raw, _, _, _ = _context(out)
    video = store.video_path(parent["video_id"])
    cfg = job["config"]
    config = run.PipelineConfig(jersey_arms=tuple(cfg.get("arms", (1, 5, 25))), jersey_full=bool(cfg.get("full")), annotate=False)
    results, total = [], len(cfg["models"])
    for k, choice in enumerate(cfg["models"]):
        control.check()
        reader = reader_for(choice)
        timer = run.Timer()
        started = time.perf_counter()
        sub = run.Control(lambda s, d, t, k=k: control.report("jersey", k * 1000 + int(1000 * d / max(t, 1)), total * 1000))
        sub.cancel_event = control.cancel_event
        jersey = run.read_jerseys(video, raw, reader, config, timer, sub)
        crops = jersey["crops_scored"]
        seconds = time.perf_counter() - started
        results.append(dict(label=reader.model.spec.label, model=jersey["model"], published_evidence=jersey["published_evidence"], seconds=round(seconds, 3),
                            model_seconds=round(timer.seconds["jersey"], 3), crops_scored=crops,
                            ms_per_scored_crop=round(1000 * timer.seconds["jersey"] / crops, 3) if crops else None, tracks=jersey["tracks"]))
    budgets = [str(a) for a in config.jersey_arms] + (["full"] if config.jersey_full else [])
    comparisons = {a: compare_budget(results, a) for a in budgets}
    primary = primary_budget(budgets)
    write_json(store.jobs / job["id"] / "experiment.json", dict(
        parent_job=parent["id"], frame_budget_for_comparison=primary, arms=list(config.jersey_arms), full=config.jersey_full, models=results,
        comparisons=comparisons, **comparisons[primary], accuracy=None,
        accuracy_note="No ground-truth jersey labels exist for this video, so no accuracy is computed. Agreement between models is not accuracy.",
        data_source=read_json(out / "manifest.json")["stages"]))
