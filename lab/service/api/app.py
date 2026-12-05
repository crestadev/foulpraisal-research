"""Local FastAPI service wrapping the headless pipeline. Bound to localhost by default. No accounts, database, queue broker or payments."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from ..jersey import inference as jr
from ..pipeline import calibration as cal
from ..pipeline import run
from . import raw as rawmod
from . import research
from .jobs import JobManager, pipeline_config
from .store import (ALLOWED_EXTENSIONS, LAB, Store, calibration_hash, load_settings, new_id, now, probe_video, read_frame_jpeg, read_json, sha256_file,
                    write_json)

LAYERS = ("boxes", "ids", "teams", "jersey", "camera", "projection")
ARMS = (1, 5, 25)
VERSION = "1.0"


def safe(obj):
    """JSON-safe copy: non-finite floats become null, never zero."""
    if isinstance(obj, dict):
        return {str(k): safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class Ok(JSONResponse):
    def __init__(self, content, **kw):
        super().__init__(safe(content), **kw)


class JerseyChoice(BaseModel):
    recipe: str
    fold: Optional[str] = None
    arms: list[int] = Field(default_factory=lambda: list(ARMS))
    full: bool = False

    @field_validator("arms")
    @classmethod
    def registered_arms(cls, v):
        if not v or any(a not in ARMS for a in v):
            raise ValueError(f"frame budgets must be chosen from {ARMS}")
        return sorted(set(v))


class AnalysisRequest(BaseModel):
    video_id: str
    detector: Literal["yolo26", "scripted_synthetic"] = "yolo26"
    player_conf: float = Field(0.40, ge=0.01, le=0.99)
    referee_conf: float = Field(0.40, ge=0.01, le=0.99)
    ball_conf: float = Field(0.12, ge=0.01, le=0.99)
    tracker_w_iou: float = Field(0.50, ge=0, le=1)
    tracker_w_app: float = Field(0.50, ge=0, le=1)
    tracker_app_thresh: float = Field(0.50, ge=0, le=1)
    jersey: Optional[JerseyChoice] = None
    annotate: bool = True
    layers: list[str] = Field(default_factory=lambda: ["boxes", "ids", "teams", "jersey", "camera"])
    calibrations: Optional[dict] = None

    @field_validator("layers")
    @classmethod
    def known_layers(cls, v):
        if any(x not in LAYERS for x in v):
            raise ValueError(f"layers must be chosen from {LAYERS}")
        return v


class CalibrationPayload(BaseModel):
    image_points: list[list[float]]
    pitch_points: list[list[float]]
    court_length: float = 105.0
    court_width: float = 68.0
    probe_points: Optional[list[list[float]]] = None


class ExperimentRequest(BaseModel):
    models: list[JerseyChoice]
    arms: list[int] = Field(default_factory=lambda: list(ARMS))
    full: bool = False

    @field_validator("models")
    @classmethod
    def at_least_two(cls, v):
        if len(v) < 1:
            raise ValueError("choose at least one model")
        return v


class AnnotateRequest(BaseModel):
    layers: list[str] = Field(default_factory=lambda: ["boxes", "ids", "teams", "jersey", "camera"])

    @field_validator("layers")
    @classmethod
    def known_layers(cls, v):
        if any(x not in LAYERS for x in v):
            raise ValueError(f"layers must be chosen from {LAYERS}")
        return v


class DemoRequest(BaseModel):
    frames: int = Field(120, ge=60, le=300)
    camera_cut: Optional[int] = Field(None, ge=30)


def calibration_diagnostics(payload):
    """Fit, consistency assessment and reprojection diagnostics. Residuals are consistency, not physical accuracy."""
    try:
        c = cal.calibration_from_payload(payload)
    except cal.CalibrationError as e:
        return dict(ok=False, code=e.code, message=str(e))
    except (KeyError, TypeError, ValueError) as e:
        return dict(ok=False, code="bad_payload", message=str(e))
    assessment = cal.assess(c)
    fitted, _ = cal._apply(c.H, c.image_points)
    back = c.to_image(c.pitch_points)
    per_point = [dict(index=i, image=c.image_points[i].tolist(), pitch=c.pitch_points[i].tolist(), projected_pitch=fitted[i].tolist(),
                      error_m=float(np.linalg.norm(fitted[i] - c.pitch_points[i])), back_projected_image=back[i].tolist(),
                      error_px=float(np.linalg.norm(back[i] - c.image_points[i])), inlier=bool(c.inliers[i]),
                      leave_one_out_m=(assessment["leave_one_out_m"]["per_point_m"][i] if assessment["leave_one_out_m"] else None))
                 for i in range(len(c.image_points))]
    probes = None
    if payload.get("probe_points"):
        p = c.project(payload["probe_points"])
        probes = [dict(image=pt, status=s, x_m=x, y_m=y) for pt, s, x, y in zip(payload["probe_points"], p.status, p.x, p.y)]
    return dict(ok=True, assessment=assessment, per_point=per_point, calibration=c.to_dict(), pitch_outline_image=c.to_image(
        [[0, 0], [c.pitch.length, 0], [c.pitch.length, c.pitch.width], [0, c.pitch.width]]).tolist(), probes=probes,
        hull_image=c.hull.tolist())


def create_app(settings=None):
    settings = settings or load_settings()
    store = Store(settings)
    mgr = JobManager(store)
    app = FastAPI(title="Foulpraisal Research Lab", version=VERSION)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"], allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Annotated-Fresh", "X-Frame-Index"])
    app.state.store, app.state.jobs, app.state.settings = store, mgr, settings

    def video_or_404(video_id):
        try:
            return store.video_meta(video_id)
        except KeyError:
            raise HTTPException(404, "Unknown video")

    def job_or_404(job_id):
        if job_id not in mgr.jobs:
            raise HTTPException(404, "Unknown job")
        return mgr.jobs[job_id]

    def analysis_or_409(job_id):
        job = job_or_404(job_id)
        if job["type"] != "analysis":
            raise HTTPException(400, "Not an analysis job")
        if job["status"] != "succeeded":
            raise HTTPException(409, f"The analysis is {job['status']}, so it has no results yet")
        return job

    def out_dir(job_id):
        return store.jobs / job_id / "out"

    def freshness(job):
        d = store.jobs / job["id"]
        out = d / "out"
        current = calibration_hash(read_json(d / "calibrations.json"))
        meta = read_json(out / "annotated_meta.json")
        exists = (out / "annotated.mp4").is_file()
        report_meta = read_json(out / "report_meta.json") or {}
        reason = None
        if exists and (not meta or meta["calibration_hash"] != current):
            reason = "The calibration changed after this video was rendered, so its overlays are out of date."
        return dict(calibration_hash=current, report_matches_calibration=report_meta.get("calibration_hash") == current,
                    annotated=dict(exists=exists, fresh=bool(exists and meta and meta["calibration_hash"] == current), stale_reason=reason,
                                   layers=(meta or {}).get("layers"), generated=(meta or {}).get("generated")))

    # ------------------------------------------------------------ system
    @app.get("/api/health")
    def health():
        gpu = None
        try:
            import torch
            gpu = dict(available=torch.cuda.is_available(), name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch=torch.__version__)
        except ImportError:
            gpu = dict(available=False, name=None, torch=None)
        return Ok(dict(status="ok", version=VERSION, host=settings.host, gpu=gpu, single_worker=True, queued_or_running=sum(
            j["status"] in ("queued", "running") for j in mgr.jobs.values())))

    @app.get("/api/config")
    def config():
        return Ok(dict(max_upload_mb=settings.max_upload_mb, allowed_extensions=list(ALLOWED_EXTENSIONS), layers=list(LAYERS), frame_budgets=list(ARMS) + ["full"],
                       defaults=dict(player_conf=0.40, referee_conf=0.40, ball_conf=0.12, tracker_w_iou=0.5, tracker_w_app=0.5, tracker_app_thresh=0.5),
                       detectors=["yolo26", "scripted_synthetic"], decision_thresholds=dict(low=jr.REGISTERED_LOW, high=jr.REGISTERED_HIGH,
                                                                                      source="registered historical rule, unchanged"),
                       pitch_default=dict(length=105.0, width=68.0), notice=jr.GENERALIZATION_NOTICE))

    @app.get("/api/models")
    def models(verify: bool = False):
        import os
        rows = []
        for spec in jr.list_models(os.environ.get("FOULPRAISAL_ORIGINAL_AI") or "."):
            exists = spec.path.is_file()
            row = dict(label=spec.label, recipe=spec.recipe, fold=spec.fold, head=spec.head, available=exists, published_hash_available=bool(spec.expected_sha256),
                       expected_sha256=spec.expected_sha256, fitting_exposure=spec.fitting_exposure, published_evidence=jr.published_evidence(spec),
                       size_mb=round(spec.path.stat().st_size / 2 ** 20, 2) if exists else None)
            if verify and exists:
                row["hash_verified"] = sha256_file(spec.path) == spec.expected_sha256
            rows.append(row)
        original = os.environ.get("FOULPRAISAL_ORIGINAL_AI")
        stages = {}
        if original:
            base = Path(original)
            stages = dict(detector=(base / "using_models" / "yolo_detection" / "best.pt").is_file(),
                          appearance=(base / "using_models" / "reid" / "osnet_x0_25_soccernet.pth").is_file())
        return Ok(dict(jersey=rows, stages=stages, original_configured=bool(original), notice=jr.GENERALIZATION_NOTICE,
                       note="Checkpoints are private artifacts and are never part of the repository."))

    # ------------------------------------------------------------ videos
    @app.post("/api/videos", status_code=201)
    async def upload(file: UploadFile = File(...), authorised: bool = Form(False)):
        name = Path(file.filename or "upload").name
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type {ext or '(none)'}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")
        if not authorised:
            raise HTTPException(422, "Confirm that you are authorised to process this footage before uploading it")
        video_id = new_id()
        d = store.videos / video_id
        d.mkdir(parents=True)
        path, size, limit = d / f"source{ext}", 0, settings.max_upload_mb * 2 ** 20
        try:
            with path.open("wb") as out:
                while block := await file.read(1 << 20):
                    size += len(block)
                    if size > limit:
                        raise HTTPException(413, f"The file exceeds the {settings.max_upload_mb} MB limit")
                    out.write(block)
            info = probe_video(path)
            if info is None:
                raise HTTPException(422, "The file could not be decoded as a video")
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        meta = dict(id=video_id, name=name, ext=ext, size_bytes=size, sha256=sha256_file(path), source_kind="user_upload", created=now(),
                    authorisation_acknowledged=True, **info)
        write_json(d / "meta.json", meta)
        return Ok(meta, status_code=201)

    @app.post("/api/demo/synthetic", status_code=201)
    def demo(req: DemoRequest = DemoRequest()):
        from ..demo import synthetic
        video_id = new_id()
        d = store.videos / video_id
        info = synthetic.make_demo(d, req.frames, req.camera_cut)
        path = d / "source.avi"
        meta = dict(id=video_id, name="synthetic-demo.avi", ext=".avi", size_bytes=path.stat().st_size, sha256=sha256_file(path), source_kind="synthetic_demo",
                    created=now(), authorisation_acknowledged=True, truth=info["truth"], demo_calibration=info["calibration_payloads"],
                    description="Generated scene with known trajectories. Detections are scripted from the known geometry. Not footage.", **probe_video(path))
        write_json(d / "meta.json", meta)
        return Ok(meta, status_code=201)

    @app.get("/api/videos")
    def videos():
        return Ok(store.list_videos())

    @app.get("/api/videos/{video_id}")
    def video(video_id: str):
        return Ok(video_or_404(video_id))

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: str):
        video_or_404(video_id)
        if any(j["video_id"] == video_id and j["status"] in ("queued", "running") for j in mgr.jobs.values()):
            raise HTTPException(409, "A job is using this video")
        store.delete_video(video_id)
        return Ok(dict(deleted=video_id))

    @app.get("/api/videos/{video_id}/file")
    def video_file(video_id: str):
        video_or_404(video_id)
        return FileResponse(store.preview_path(video_id), media_type="video/mp4")

    @app.get("/api/videos/{video_id}/frame")
    def video_frame(video_id: str, index: int = Query(0, ge=0)):
        video_or_404(video_id)
        try:
            return Response(read_frame_jpeg(store.video_path(video_id), index), media_type="image/jpeg", headers={"X-Frame-Index": str(index)})
        except IndexError as e:
            raise HTTPException(404, str(e))

    # ------------------------------------------------------------ jobs
    @app.post("/api/jobs", status_code=202)
    def create_job(req: AnalysisRequest):
        meta = video_or_404(req.video_id)
        if req.detector == "scripted_synthetic" and meta["source_kind"] != "synthetic_demo":
            raise HTTPException(422, "Scripted detections exist only for synthetic demonstration videos")
        if req.jersey:
            try:
                spec = jr.select_model(req.jersey.recipe, req.jersey.fold)
            except ValueError as e:
                raise HTTPException(422, str(e))
            if not spec.path.is_file():
                raise HTTPException(422, f"The checkpoint for {spec.label} is not available on this machine")
        cfg = req.model_dump(exclude={"video_id", "calibrations"})
        if req.calibrations:
            for seg, payload in req.calibrations.items():
                d = calibration_diagnostics(payload)
                if not d["ok"]:
                    raise HTTPException(422, f"Calibration for segment {seg}: {d['message']}")
        return Ok(mgr.submit("analysis", req.video_id, cfg, calibrations=req.calibrations), status_code=202)

    @app.get("/api/jobs")
    def list_jobs():
        return Ok(mgr.list())

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = job_or_404(job_id)
        return Ok(dict(job, freshness=freshness(job)) if job["type"] == "analysis" and job["status"] == "succeeded" else job)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job_or_404(job_id)
        return Ok(mgr.cancel(job_id))

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry(job_id: str):
        job_or_404(job_id)
        try:
            return Ok(mgr.retry(job_id), status_code=202)
        except ValueError as e:
            raise HTTPException(409, str(e))

    # ------------------------------------------------------------ results
    @app.get("/api/jobs/{job_id}/report")
    def report(job_id: str):
        job = analysis_or_409(job_id)
        return Ok(dict(report=read_json(out_dir(job_id) / "report.json"), manifest=read_json(out_dir(job_id) / "manifest.json"), freshness=freshness(job),
                       provenance=rawmod.provenance(out_dir(job_id))))

    @app.get("/api/jobs/{job_id}/raw/frames")
    def raw_frames(job_id: str, offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=200)):
        analysis_or_409(job_id)
        return Ok(rawmod.frames(out_dir(job_id), offset, limit))

    @app.get("/api/jobs/{job_id}/raw/movement")
    def raw_movement(job_id: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500), track_id: Optional[int] = None):
        analysis_or_409(job_id)
        return Ok(rawmod.movement(out_dir(job_id), offset, limit, track_id))

    @app.get("/api/jobs/{job_id}/jersey")
    def jersey(job_id: str):
        analysis_or_409(job_id)
        return Ok(read_json(out_dir(job_id) / "raw" / "jersey.json") or dict(status="not_run"))

    @app.get("/api/jobs/{job_id}/frame")
    def job_frame(job_id: str, index: int = Query(0, ge=0), segment: Optional[int] = None):
        job = job_or_404(job_id)
        if segment is not None:
            segs = (read_json(out_dir(job_id) / "report.json") or {}).get("camera", {}).get("segments", [])
            match = [s for s in segs if s["id"] == segment]
            if not match:
                raise HTTPException(404, "Unknown camera segment")
            index = match[0]["start"]
        return video_frame(job["video_id"], index)

    # ------------------------------------------------------------ calibration
    @app.post("/api/calibration/preview")
    def calibration_preview(payload: CalibrationPayload):
        return Ok(calibration_diagnostics(payload.model_dump()))

    @app.get("/api/jobs/{job_id}/calibration")
    def get_calibration(job_id: str):
        job = analysis_or_409(job_id)
        saved = read_json(store.jobs / job_id / "calibrations.json") or {}
        rep = read_json(out_dir(job_id) / "report.json")
        segments = []
        for s in rep["camera"]["segments"]:
            payload = saved.get(str(s["id"]))
            segments.append(dict(s, saved_payload=payload, diagnostics=calibration_diagnostics(payload) if payload else None,
                                 projection_reasons=rep["calibration"]["segments"].get(str(s["id"]))))
        meta = store.video_meta(job["video_id"])
        return Ok(dict(segments=segments, freshness=freshness(job), demo_payloads=meta.get("demo_calibration"),
                       camera_state_counts=rep["camera"]["state_counts"], statement=cal.STATEMENT, pairing_note=cal.PAIRING_NOTE))

    @app.put("/api/jobs/{job_id}/calibration/{segment}")
    def put_calibration(job_id: str, segment: int, payload: CalibrationPayload):
        job = analysis_or_409(job_id)
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        d = calibration_diagnostics(payload.model_dump(exclude={"probe_points"}))
        if not d["ok"]:
            raise HTTPException(422, dict(code=d["code"], message=d["message"]))
        rep = read_json(out_dir(job_id) / "report.json")
        if segment not in [s["id"] for s in rep["camera"]["segments"]]:
            raise HTTPException(404, "Unknown camera segment")
        path = store.jobs / job_id / "calibrations.json"
        saved = read_json(path) or {}
        saved[str(segment)] = payload.model_dump(exclude={"probe_points"})
        write_json(path, saved)
        return Ok(dict(saved=True, segment=segment, diagnostics=d, freshness=freshness(job), reanalysis_needed=True))

    @app.delete("/api/jobs/{job_id}/calibration/{segment}")
    def delete_calibration(job_id: str, segment: int):
        job = analysis_or_409(job_id)
        path = store.jobs / job_id / "calibrations.json"
        saved = read_json(path) or {}
        saved.pop(str(segment), None)
        write_json(path, saved)
        return Ok(dict(removed=segment, freshness=freshness(job), reanalysis_needed=True))

    @app.post("/api/jobs/{job_id}/reanalyse")
    def reanalyse(job_id: str):
        job = analysis_or_409(job_id)
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        payloads = read_json(store.jobs / job_id / "calibrations.json") or None
        rep = run.reanalyse(out_dir(job_id), payloads, pipeline_config(job["config"]))
        write_json(out_dir(job_id) / "report_meta.json", dict(calibration_hash=calibration_hash(payloads), generated=now()))
        return Ok(dict(report=rep, freshness=freshness(job), models_run=False))

    # ------------------------------------------------------------ annotated video
    @app.post("/api/jobs/{job_id}/annotate", status_code=202)
    def annotate(job_id: str, req: AnnotateRequest = AnnotateRequest()):
        job = analysis_or_409(job_id)
        return Ok(mgr.submit("annotate", job["video_id"], dict(layers=req.layers), parent_job=job_id), status_code=202)

    @app.get("/api/jobs/{job_id}/annotated")
    def annotated(job_id: str):
        job = analysis_or_409(job_id)
        path = out_dir(job_id) / "annotated.mp4"
        if not path.is_file():
            raise HTTPException(404, "No annotated video has been rendered for this analysis")
        f = freshness(job)["annotated"]
        return FileResponse(path, media_type="video/mp4", headers={"X-Annotated-Fresh": "true" if f["fresh"] else "false"})

    # ------------------------------------------------------------ experiments
    @app.post("/api/jobs/{job_id}/experiments", status_code=202)
    def experiment(job_id: str, req: ExperimentRequest):
        job = analysis_or_409(job_id)
        for m in req.models:
            try:
                spec = jr.select_model(m.recipe, m.fold)
            except ValueError as e:
                raise HTTPException(422, str(e))
            if not spec.path.is_file():
                raise HTTPException(422, f"The checkpoint for {spec.label} is not available on this machine")
        if any(a not in ARMS for a in req.arms):
            raise HTTPException(422, f"frame budgets must be chosen from {ARMS}")
        return Ok(mgr.submit("experiment", job["video_id"], dict(models=[m.model_dump() for m in req.models], arms=req.arms, full=req.full), parent_job=job_id), status_code=202)

    @app.get("/api/experiments/{experiment_id}")
    def get_experiment(experiment_id: str):
        job = job_or_404(experiment_id)
        if job["type"] != "experiment":
            raise HTTPException(400, "Not an experiment")
        result = read_json(store.jobs / experiment_id / "experiment.json")
        return Ok(dict(job=job, result=result))

    # ------------------------------------------------------------ artifacts
    def artifact_table(job_id):
        out = out_dir(job_id)
        table = {}
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in (".csv", ".json", ".mp4") and not p.name.endswith(".tmp") and p.name not in ("annotated.partial.mp4",):
                table[p.name] = p
        for name, rel in (("raw-frames.jsonl", "raw/frames.jsonl"), ("raw-jersey.json", "raw/jersey.json"), ("raw-teams.json", "raw/teams.json"),
                          ("raw-camera-segments.json", "raw/camera_segments.json")):
            if (out / rel).is_file():
                table[name] = out / rel
        return table

    @app.get("/api/jobs/{job_id}/artifacts")
    def artifacts(job_id: str):
        job = analysis_or_409(job_id)
        sums = read_json(out_dir(job_id) / "checksums.json") or {}
        fresh = freshness(job)
        return Ok([dict(name=n, size_bytes=p.stat().st_size, kind=p.suffix.lstrip("."), stale=(n == "annotated.mp4" and not fresh["annotated"]["fresh"]) or
                        (n not in ("annotated.mp4",) and not n.startswith("raw-") and not fresh["report_matches_calibration"]),
                        sha256_at_generation=sums.get(p.relative_to(out_dir(job_id)).as_posix())) for n, p in artifact_table(job_id).items()])

    @app.get("/api/jobs/{job_id}/artifacts/{name}")
    def artifact(job_id: str, name: str):
        analysis_or_409(job_id)
        table = artifact_table(job_id)
        if name not in table:
            raise HTTPException(404, "Unknown artifact")
        return FileResponse(table[name], filename=name)

    # ------------------------------------------------------------ research records (read only)
    @app.get("/api/research/documents")
    def research_documents():
        return Ok(research.documents())

    @app.get("/api/research/document")
    def research_document(id: str):
        try:
            path = research.resolve(id, research.DOC_GLOBS)
        except KeyError:
            raise HTTPException(404, "Unknown document")
        return Ok(dict(id=id, text=path.read_text(encoding="utf-8", errors="replace")))

    @app.get("/api/research/figures")
    def research_figures():
        return Ok(research.figures())

    @app.get("/api/research/figure")
    def research_figure(id: str):
        try:
            return FileResponse(research.resolve(id, research.FIGURE_GLOBS))
        except KeyError:
            raise HTTPException(404, "Unknown figure")

    @app.get("/api/research/benchmarks")
    def research_benchmarks():
        return Ok(research.benchmarks())

    dist = LAB / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            target = (dist / path).resolve()
            return FileResponse(target if dist.resolve() in target.parents and target.is_file() else dist / "index.html")
    return app
