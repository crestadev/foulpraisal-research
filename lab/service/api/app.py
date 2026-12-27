"""Local FastAPI service wrapping the headless pipeline. Bound to localhost by default. No accounts, database, queue broker or payments."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
from functools import wraps
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import unquote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from .. import evaluation, foul
from ..jersey import inference as jr, visible
from ..pipeline import calibration as cal
from ..pipeline import camera as cam
from ..pipeline import export, geometry, pan, run, touchline
from ..pipeline.stages import DETECTOR_FLOOR
from . import raw as rawmod
from . import evaluations, incidents, research, scans
from .jobs import JobManager, job_videos, pipeline_config, report_metadata
from .store import (ALLOWED_EXTENSIONS, LAB, Store, calibration_hash, load_settings, new_id, now, probe_video, read_frame_jpeg, read_json, sha256_file,
                    write_json)

LAYERS = ("boxes", "ids", "teams", "jersey", "camera", "projection", "pitch", "motion")
DEFAULT_LAYERS = ["boxes", "ids", "teams", "jersey", "camera", "motion"]
ARMS = (1, 5, 25)
VERSION = "1.4"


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


class FrameBudgets(BaseModel):
    arms: list[int] = Field(default_factory=lambda: list(ARMS))
    full: bool = False

    @field_validator("arms")
    @classmethod
    def registered_arms(cls, v):
        if any(a not in ARMS for a in v):
            raise ValueError(f"frame budgets must be chosen from {ARMS}")
        return sorted(set(v))

    @model_validator(mode="after")
    def require_budget(self):
        if not self.arms and not self.full:
            raise ValueError("Choose a frame budget or the full tracklet")
        return self


class JerseyChoice(FrameBudgets):
    recipe: str
    fold: Optional[str] = None


class AnalysisRequest(BaseModel):
    video_id: str
    detector: Literal["yolo26", "scripted_synthetic"] = "yolo26"
    player_conf: float = Field(0.40, ge=DETECTOR_FLOOR, le=0.99)
    referee_conf: float = Field(0.40, ge=DETECTOR_FLOOR, le=0.99)
    ball_conf: float = Field(0.12, ge=DETECTOR_FLOOR, le=0.99)
    tracker_w_iou: float = Field(0.50, ge=0, le=1)
    tracker_w_app: float = Field(0.50, ge=0, le=1)
    tracker_app_thresh: float = Field(0.50, ge=0, le=1)
    jersey: Optional[JerseyChoice] = None
    visible_digits: bool = False
    annotate: bool = True
    layers: list[str] = Field(default_factory=lambda: list(DEFAULT_LAYERS))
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
    frame_indices: Optional[list[int]] = None           # the frame each image point was clicked on, any usable frames of the shot
    frame_index: Optional[int] = Field(None, ge=0)      # one frame for all points
    probe_points: Optional[list[list[float]]] = None    # points on the view frame
    view_frame: Optional[int] = Field(None, ge=0)       # the frame of the shot to draw the points and the projected pitch markings on


class ExperimentRequest(FrameBudgets):
    models: list[JerseyChoice]

    @field_validator("models")
    @classmethod
    def at_least_two(cls, v):
        if len(v) < 2:
            raise ValueError("Choose at least two models to compare")
        return v


class AnnotateRequest(BaseModel):
    layers: list[str] = Field(default_factory=lambda: list(DEFAULT_LAYERS))

    @field_validator("layers")
    @classmethod
    def known_layers(cls, v):
        if any(x not in LAYERS for x in v):
            raise ValueError(f"layers must be chosen from {LAYERS}")
        return v


class TrackCorrection(BaseModel):
    track_id: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    team: Literal[0, 1, 2]
    identity: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    reason: str = Field(min_length=1, max_length=240)
    version: int = Field(ge=0)


class DemoRequest(BaseModel):
    frames: int = Field(120, ge=60, le=300)
    camera_cut: Optional[int] = Field(None, ge=30)


def _view(camera, segment, frame, size, clicked, frames, c=None):
    """What one frame of the shot shows: every clicked point carried to it by the camera registration and, with a fit, the projected
    pitch markings and the outline of the region inside which positions are trusted."""
    n = len(camera.state)
    inside = 0 <= frame < n
    same = inside and (segment is None or int(camera.segment[frame]) == int(segment))
    to_frame = camera.from_reference(frame) if same else None
    if to_frame is None:
        return dict(frame=frame, usable=False, state="out_of_range" if not inside else "other_shot" if not same else camera.state[frame],
                    markings=[], points=[None] * len(clicked), trusted_region=None)
    points = []
    for p, f in zip(clicked, frames):
        if f == frame:
            points.append([float(p[0]), float(p[1])])
        elif 0 <= f < n and camera.usable[f] and camera.segment[f] == camera.segment[frame]:
            mapped = cam._apply(to_frame, camera.map_to_reference([f], [p]))
            points.append(camera.image_pixels(frame, mapped)[0].tolist())
        else:
            points.append(None)
    markings = cal.markings_in_image(c, to_frame, size) if c is not None else []
    return dict(frame=frame, usable=True, state=camera.state[frame], points=points,
                markings=[np.asarray(camera.image_pixels(frame, line)).tolist() for line in markings],
                trusted_region=camera.image_pixels(frame, cam._apply(to_frame, c.hull)).tolist() if c is not None else None)


def calibration_diagnostics(payload, camera=None, segment=None, size=None, pan_evidence=None):
    """Fit, consistency assessment and reprojection diagnostics. Residuals are consistency, not physical accuracy.

    With a camera, each image point is in the pixels of the frame it was clicked on. The points are carried to the reference frame of
    the shot before the fit, which is the fit used for every projection. `view` describes one frame of the shot (view_frame, by
    default the frame of the first point), and is returned even when there are too few points to fit.
    """
    view_of = None
    try:
        clicked = np.asarray(payload["image_points"], float).reshape(-1, 2)
        frames = run.point_frames(payload) if camera is not None else None
        if frames:
            target = int(payload["view_frame"]) if payload.get("view_frame") is not None else frames[0]
            view_of = lambda c: _view(camera, segment, target, size, clicked, frames, c)  # noqa: E731
        c = cal.calibration_from_payload(run.reference_payload(payload, camera, segment))
    except cal.CalibrationError as e:
        return dict(ok=False, code=e.code, message=str(e), view=view_of(None) if view_of else None)
    except (KeyError, TypeError, ValueError, IndexError) as e:
        return dict(ok=False, code="bad_payload", message=str(e), view=None)
    # The clicked-point fit stays in the original camera coordinates. Display pitch
    # markings and probe positions using the same correction as the movement report.
    display = camera
    if frames and pan_evidence:
        display, _ = pan.for_pitch(camera, pan_evidence, {int(segment): c})
    view = _view(display, segment, target, size, clicked, frames, c) if frames else None
    assessment = cal.assess(c)
    fitted, _ = cal._apply(c.H, c.image_points)
    back = c.to_image(c.pitch_points)
    if frames:   # back-projection of each pitch point in the pixels of the frame its image point was clicked on
        back = np.array([cam._apply(camera.from_reference(f), back[i:i + 1])[0] for i, f in enumerate(frames)])
    per_point = [dict(index=i, image=clicked[i].tolist(), frame=frames[i] if frames else None, pitch=c.pitch_points[i].tolist(),
                      projected_pitch=fitted[i].tolist(), error_m=float(np.linalg.norm(fitted[i] - c.pitch_points[i])),
                      back_projected_image=back[i].tolist(), error_px=float(np.linalg.norm(back[i] - clicked[i])), inlier=bool(c.inliers[i]),
                      leave_one_out_m=(assessment["leave_one_out_m"]["per_point_m"][i] if assessment["leave_one_out_m"] else None))
                 for i in range(len(c.image_points))]
    probes = None
    if payload.get("probe_points") and (view is None or view["usable"]):
        pts = np.asarray(payload["probe_points"], float).reshape(-1, 2)
        p = c.project(pts if view is None else display.map_to_reference(np.full(len(pts), view["frame"]), pts))
        probes = [dict(image=pt, status=s, x_m=x, y_m=y) for pt, s, x, y in zip(payload["probe_points"], p.status, p.x, p.y)]
    return dict(ok=True, assessment=assessment, per_point=per_point, calibration=c.to_dict(), view=view, probes=probes)


def pre_analysis_diagnostics(payload, meta):
    """Diagnostics of a calibration marked before the analysis. The camera is not registered yet, so every point is on one frame and
    the fit can be drawn on that frame only. The analysis carries it through the shot that frame belongs to."""
    try:
        frames = sorted(set(run.point_frames(payload) or [0]))
    except (cal.CalibrationError, KeyError, TypeError, ValueError) as e:
        return dict(ok=False, code=getattr(e, "code", "bad_payload"), message=str(e), view=None)
    if len(frames) > 1:
        return dict(ok=False, code="several_frames", message="Before the analysis, every point must be marked on the same frame", view=None)
    if not 0 <= frames[0] < meta["frames"]:
        return dict(ok=False, code="frame_out_of_range", message=f"frame {frames[0]} is not in this video", view=None)
    d = calibration_diagnostics(dict(payload, frame_index=frames[0], frame_indices=None), cam.CameraMotion.static(meta["frames"]), 0,
                                (meta["width"], meta["height"]))
    view = d.get("view")
    if view and view["frame"] != frames[0]:
        d.update(view=dict(frame=view["frame"], usable=False, state="not_analysed", markings=[], points=[None] * len(view["points"]), trusted_region=None),
                 probes=None)
    return d


def create_app(settings=None):
    settings = settings or load_settings()
    store = Store(settings)
    mgr = JobManager(store)
    edit_lock = threading.RLock()

    def locked(lock):
        def decorate(fn):
            @wraps(fn)
            def call(*args, **kwargs):
                with lock:
                    return fn(*args, **kwargs)
            return call
        return decorate
    app = FastAPI(title="Foulpraisal Research Lab", version=VERSION)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"], allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Annotated-Fresh", "X-Frame-Index"])
    app.state.store, app.state.jobs, app.state.settings = store, mgr, settings

    def video_or_404(video_id):
        try:
            return store.video_meta(video_id)
        except KeyError:
            raise HTTPException(404, "Unknown video")

    def listed(meta):
        return dict(meta, calibrated=(store.videos / meta["id"] / "calibration.json").is_file())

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

    raw_cache, raw_lock = {}, threading.Lock()

    def raw_of(job_id):
        """Raw records of one analysis (camera registration and tracks), re-read only when the analysis is re-run."""
        path = out_dir(job_id) / "raw" / "frames.jsonl"
        key = (job_id, path.stat().st_mtime_ns)
        with raw_lock:
            if raw_cache.get("key") != key:
                raw_cache.update(key=key, raw=run.load_raw(path.parent))
            return raw_cache["raw"]

    def diagnostics_for(job_id, segment, payload):
        raw = raw_of(job_id)
        return calibration_diagnostics(payload, raw.camera, segment, (raw.width, raw.height), raw.pan_evidence)

    @locked(export.publication_lock)
    def freshness(job):
        d = store.jobs / job["id"]
        out = d / "out"
        current = calibration_hash(read_json(d / "calibrations.json"))
        meta = read_json(out / "annotated_meta.json")
        exists = (out / "annotated.mp4").is_file()
        report_meta = read_json(out / "report_meta.json") or {}
        matches = report_meta.get("calibration_hash") == current
        reason = None
        if exists and (not matches or not meta or meta.get("calibration_hash") != current):
            reason = "The calibration changed after this video was rendered, so its overlays are out of date."
        elif exists and (not report_meta.get("revision") or meta.get("report_revision") != report_meta["revision"]):
            reason = "Redraw the video to match the current report."
        return dict(calibration_hash=current, report_matches_calibration=matches, report_revision=report_meta.get("revision"),
                    annotated=dict(exists=exists, fresh=exists and reason is None, stale_reason=reason,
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
        return Ok(dict(max_upload_mb=settings.max_upload_mb, max_match_mb=settings.match_limit, allowed_extensions=list(ALLOWED_EXTENSIONS),
                       layers=list(LAYERS), frame_budgets=list(ARMS) + ["full"], visible_digits=visible.available(),
                       defaults=dict(player_conf=0.40, referee_conf=0.40, ball_conf=0.12, tracker_w_iou=0.5, tracker_w_app=0.5, tracker_app_thresh=0.5),
                       detectors=["yolo26", "scripted_synthetic"], detector_floor=DETECTOR_FLOOR, decision_thresholds=dict(low=jr.REGISTERED_LOW, high=jr.REGISTERED_HIGH,
                                                                                      source="registered historical rule, unchanged"),
                       pitch_default=dict(length=105.0, width=68.0), notice=jr.GENERALIZATION_NOTICE))

    @app.get("/api/models")
    def models(verify: bool = False):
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
        return Ok(dict(jersey=rows, stages=stages, foul=foul.availability(), original_configured=bool(original), notice=jr.GENERALIZATION_NOTICE,
                       note="Checkpoints are private artifacts and are never part of the repository."))

    # ------------------------------------------------------------ videos
    @app.post("/api/videos", status_code=201)
    async def upload(file: UploadFile = File(...), authorised: bool = Form(False)):
        async def blocks():
            while block := await file.read(1 << 20):
                yield block
        return await save_video(file.filename, authorised, blocks(), settings.max_upload_mb)

    @app.put("/api/videos/match", status_code=201)
    async def upload_match(request: Request):
        """Stream the video body directly to the library without a second, multipart spool file."""
        name = unquote(request.headers.get("x-video-name", ""))
        acknowledged = request.headers.get("x-authorised") == "true"
        length = request.headers.get("content-length")
        if length and int(length) > settings.match_limit * 2 ** 20:
            raise HTTPException(413, f"The file exceeds the {settings.match_limit} MB match limit")
        return await save_video(name, acknowledged, request.stream(), settings.match_limit)

    async def save_video(filename, authorised, blocks, limit_mb):
        name = Path(filename or "upload").name
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type {ext or '(none)'}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")
        if not authorised:
            raise HTTPException(422, "Confirm that you are authorised to process this footage before uploading it")
        video_id = new_id()
        d = store.videos / video_id
        d.mkdir(parents=True)
        path, size, digest = d / f"source{ext}", 0, hashlib.sha256()
        try:
            with path.open("wb") as out:
                async for block in blocks:
                    size += len(block)
                    if size > limit_mb * 2 ** 20:
                        raise HTTPException(413, f"The file exceeds the {limit_mb} MB limit")
                    digest.update(block)
                    await run_in_threadpool(out.write, block)
            info = await run_in_threadpool(probe_video, path)
            if info is None:
                raise HTTPException(422, "The file could not be decoded as a video")
            meta = dict(id=video_id, name=name, ext=ext, size_bytes=size, sha256=digest.hexdigest(), source_kind="user_upload", created=now(),
                        authorisation_acknowledged=True, **info)
            write_json(d / "meta.json", meta)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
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
        return Ok([listed(v) for v in store.list_videos()])

    @app.get("/api/videos/{video_id}")
    def video(video_id: str):
        return Ok(listed(video_or_404(video_id)))

    @app.delete("/api/videos/{video_id}")
    @locked(edit_lock)
    def delete_video(video_id: str):
        """Deletes the video and every analysis made from it, so no analysis is left pointing at a missing video."""
        video_or_404(video_id)
        with mgr.lock:
            if any(video_id in job_videos(j) and j["status"] in ("queued", "running") for j in mgr.jobs.values()):
                raise HTTPException(409, "A job is using this video")
            removed = mgr.remove_jobs_of(video_id)
            store.delete_video(video_id)
        return Ok(dict(deleted=video_id, analyses_deleted=removed))

    @app.get("/api/videos/{video_id}/file")
    def video_file(video_id: str):
        video_or_404(video_id)
        return FileResponse(store.preview_path(video_id), media_type="video/mp4")

    @app.get("/api/videos/{video_id}/frame")
    def video_frame(video_id: str, index: int = Query(0, ge=0), width: Optional[int] = Query(None, ge=64, le=1920)):
        video_or_404(video_id)
        try:
            return Response(read_frame_jpeg(store.video_path(video_id), index, width=width), media_type="image/jpeg", headers={"X-Frame-Index": str(index)})
        except IndexError as e:
            raise HTTPException(404, str(e))

    # ------------------------------------------------------------ calibration before the analysis
    @app.get("/api/videos/{video_id}/calibration")
    def get_video_calibration(video_id: str):
        """Shaped like the per-shot calibration of an analysis, with the whole video as one shot, because the shots are not known yet."""
        meta = video_or_404(video_id)
        payload = read_json(store.video_dir(video_id) / "calibration.json")
        n = meta["frames"]
        shot = dict(id=0, start=0, end=n - 1, started_by="start", frames=n, usable_frames=n, usable_ranges=[[0, n - 1]], start_s=0.0, person_samples=None,
                    mean_people=None, saved_payload=payload, diagnostics=pre_analysis_diagnostics(payload, meta) if payload else None, projection_reasons=None)
        return Ok(dict(segments=[shot], before_analysis=True, freshness=None, demo_payloads=meta.get("demo_calibration"),
                       frame_size=[meta["width"], meta["height"]], camera_state_counts={}, statement=cal.STATEMENT, pairing_note=cal.PAIRING_NOTE))

    @app.post("/api/videos/{video_id}/calibration/preview")
    def preview_video_calibration(video_id: str, payload: CalibrationPayload):
        return Ok(pre_analysis_diagnostics(payload.model_dump(), video_or_404(video_id)))

    @app.put("/api/videos/{video_id}/calibration")
    def put_video_calibration(video_id: str, payload: CalibrationPayload):
        """Used by every analysis of this video that is started afterwards."""
        meta = video_or_404(video_id)
        body = payload.model_dump(exclude={"probe_points", "view_frame"}, exclude_none=True)
        d = pre_analysis_diagnostics(body, meta)
        if not d["ok"]:
            raise HTTPException(422, dict(code=d["code"], message=d["message"]))
        body = dict({k: v for k, v in body.items() if k != "frame_indices"}, frame_index=(run.point_frames(body) or [0])[0])
        write_json(store.video_dir(video_id) / "calibration.json", body)
        return Ok(dict(saved=True, diagnostics=d))

    @app.delete("/api/videos/{video_id}/calibration")
    def delete_video_calibration(video_id: str):
        video_or_404(video_id)
        (store.video_dir(video_id) / "calibration.json").unlink(missing_ok=True)
        return Ok(dict(removed=True))

    # ------------------------------------------------------------ jobs
    @app.post("/api/jobs", status_code=202)
    @locked(edit_lock)
    def create_job(req: AnalysisRequest):
        meta = video_or_404(req.video_id)
        if req.visible_digits and (not req.jersey or not visible.available()):
            raise HTTPException(422, "Visible digits require a reference reader and the existing local Impact font.")
        if req.detector == "scripted_synthetic" and meta["source_kind"] != "synthetic_demo":
            raise HTTPException(422, "Scripted detections exist only for synthetic demonstration videos")
        if req.jersey:
            try:
                spec = jr.select_model(req.jersey.recipe, req.jersey.fold)
            except (ValueError, RuntimeError) as e:
                raise HTTPException(422, str(e))
            if not spec.path.is_file():
                raise HTTPException(422, f"The checkpoint for {spec.label} is not available on this machine")
        cfg = req.model_dump(exclude={"video_id", "calibrations"})
        cfg["scripted_tracks"] = req.detector == "scripted_synthetic" and not os.environ.get("FOULPRAISAL_ORIGINAL_AI")
        if req.calibrations:
            for seg, payload in req.calibrations.items():
                d = calibration_diagnostics(payload)
                if not d["ok"]:
                    raise HTTPException(422, f"Calibration for segment {seg}: {d['message']}")
        return Ok(mgr.submit("analysis", req.video_id, cfg, calibrations=req.calibrations,
                             pre_calibration=read_json(store.video_dir(req.video_id) / "calibration.json")), status_code=202)

    @app.get("/api/jobs")
    def list_jobs():
        known = {v["id"] for v in store.list_videos()}
        return Ok([dict(j, video_missing=not job_videos(j) <= known) for j in mgr.list()])

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = job_or_404(job_id)
        return Ok(dict(job, freshness=freshness(job)) if job["type"] == "analysis" and job["status"] == "succeeded" else job)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job_or_404(job_id)
        return Ok(mgr.cancel(job_id))

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    @locked(edit_lock)
    def retry(job_id: str):
        job = job_or_404(job_id)
        if job["type"] == "foul" and job["status"] in ("failed", "cancelled"):
            check_incident(job["config"])
        if job["type"] == "foul_scan" and job["status"] in ("failed", "cancelled"):
            check_scan(job["video_id"])
        if job["type"] == "foul_evaluation" and job["status"] in ("failed", "cancelled"):
            require_v7c()
        try:
            return Ok(mgr.retry(job_id), status_code=202)
        except KeyError:
            raise HTTPException(404, "Missing cohort recording")
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except ValueError as e:
            raise HTTPException(409, str(e))

    def require_v7c():
        model = foul.availability()
        if not model["available"]:
            raise HTTPException(503, " ".join(model["issues"]))

    def check_scan(video_id):
        try:
            scans.check_video(video_or_404(video_id))
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        require_v7c()

    @app.post("/api/scans", status_code=202)
    @locked(edit_lock)
    def submit_scan(req: scans.Scan):
        check_scan(req.video_id)
        return Ok(mgr.submit("foul_scan", req.video_id, req.model_dump(exclude={"video_id"})), status_code=202)

    def scan_dir(job_id):
        job = job_or_404(job_id)
        if job["type"] != "foul_scan":
            raise HTTPException(400, "Expected a full-match scan")
        if job["status"] != "succeeded":
            raise HTTPException(409, f"Scan is {job['status']}. No complete result is available.")
        directory = store.jobs / job_id
        if not (directory / "scan.json").is_file():
            raise HTTPException(404, "Scan result unavailable")
        return directory

    @app.get("/api/scans/{job_id}")
    def scan_result(job_id: str, download: bool = False):
        return FileResponse(scan_dir(job_id) / "scan.json", media_type="application/json",
                            filename=f"scan-{job_id}.json" if download else None)

    @app.get("/api/scans/{job_id}/export/{table}")
    def scan_table(job_id: str, table: Literal["windows", "candidates"]):
        path = scan_dir(job_id) / scans.EXPORTS[table]
        if not path.is_file():
            raise HTTPException(404, "Scan table unavailable")
        return FileResponse(path, media_type="text/csv", filename=f"scan-{job_id}-{table}.csv")

    @app.get("/api/scans/{job_id}/windows/{index}/preview")
    def scan_preview(job_id: str, index: int):
        directory = scan_dir(job_id)
        record = read_json(directory / "scan.json")
        if not 0 <= index < len(record["windows"]):
            raise HTTPException(404, "Unknown scan window")
        video_id = record["video_id"]
        meta = video_or_404(video_id)
        if not meta.get("authorisation_acknowledged") or meta["sha256"] != record["sha256"]:
            raise HTTPException(409, "The original authorised source is unavailable")
        try:
            clip = scans.preview(store.video_path(video_id), directory, record["windows"][index])
        except (OSError, subprocess.SubprocessError):
            raise HTTPException(422, "Could not render the local preview")
        return Response(clip, media_type="video/mp4", headers={"Cache-Control": "private, no-store"})

    @app.get("/api/evaluations/protocol")
    def evaluation_protocol():
        return Ok(evaluation.PROTOCOL)

    @app.post("/api/evaluations", status_code=202)
    @locked(edit_lock)
    def submit_evaluation(req: evaluation.Cohort):
        try:
            evaluations.check_sources(mgr, req)
        except KeyError:
            raise HTTPException(404, "Unknown cohort recording")
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        require_v7c()
        return Ok(mgr.submit("foul_evaluation", req.matches[0].video_id, evaluations.registration(req), cohort=req),
                  status_code=202)

    def evaluation_dir(job_id):
        job = job_or_404(job_id)
        if job["type"] != "foul_evaluation":
            raise HTTPException(400, "Expected a full-match evaluation")
        if job["status"] != "succeeded":
            raise HTTPException(409, f"Evaluation is {job['status']}. No complete cohort report is available.")
        directory = store.jobs / job_id
        if not (directory / "evaluation.json").is_file():
            raise HTTPException(404, "Evaluation result unavailable")
        return directory

    @app.get("/api/evaluations/{job_id}")
    def evaluation_report(job_id: str, download: bool = False):
        path = evaluation_dir(job_id) / "evaluation.json"
        return FileResponse(path, media_type="application/json",
                            filename=f"evaluation-{job_id}.json" if download else None)

    @app.get("/api/evaluations/{job_id}/export/{table}")
    def evaluation_table(job_id: str, table: Literal["events", "matches"]):
        path = evaluation_dir(job_id) / evaluations.EXPORTS[table]
        if not path.is_file():
            raise HTTPException(404, "Evaluation table unavailable")
        return FileResponse(path, media_type="text/csv", filename=f"evaluation-{job_id}-{table}.csv")

    # One grouped incident per job, independent of tracking and pitch calibration.
    def check_incident(config):
        try:
            incidents.sources(store, config["views"])
        except KeyError:
            raise HTTPException(404, "Unknown incident video")
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        require_v7c()

    @app.post("/api/incidents", status_code=202)
    @locked(edit_lock)
    def submit_incident(req: incidents.Incident):
        config = req.model_dump()
        check_incident(config)
        return Ok(mgr.submit("foul", req.views[0].video_id, config), status_code=202)

    def incident_result(job_id):
        job = job_or_404(job_id)
        if job["type"] != "foul":
            raise HTTPException(400, "This job is not a foul review")
        if job["status"] != "succeeded":
            raise HTTPException(409, f"The incident job is {job['status']}. No result is available.")
        return store.jobs / job_id

    @app.get("/api/incidents/{job_id}")
    def get_incident(job_id: str, download: bool = False):
        path = incident_result(job_id) / "incident.json"
        if not path.is_file():
            raise HTTPException(404, "Incident result unavailable")
        return FileResponse(path, media_type="application/json", filename=f"incident-{job_id}.json" if download else None)

    @app.get("/api/incidents/{job_id}/samples/{index}")
    def incident_samples(job_id: str, index: int):
        path = incident_result(job_id) / f"samples-{index}.jpg"
        if not 0 <= index < len(mgr.get(job_id)["config"]["views"]) or not path.is_file():
            raise HTTPException(404, "Unknown camera view")
        return FileResponse(path, media_type="image/jpeg")

    # ------------------------------------------------------------ results
    @app.get("/api/jobs/{job_id}/report")
    @locked(export.publication_lock)
    def report(job_id: str):
        job = analysis_or_409(job_id)
        return Ok(dict(report=read_json(out_dir(job_id) / "report.json"), manifest=read_json(out_dir(job_id) / "manifest.json"), freshness=freshness(job),
                       provenance=rawmod.provenance(out_dir(job_id))))

    # Human assignments are a reversible layer over the original tracking records.
    def correction_log(job_id):
        analysis_or_409(job_id)
        events = read_json(store.job_dir(job_id) / "corrections.json", [])
        removed = {event["undo"] for event in events if "undo" in event}
        active = [event for event in events if "undo" not in event and event["id"] not in removed]
        return dict(job_id=job_id, version=len(events), events=events, active=active)

    @app.get("/api/jobs/{job_id}/corrections")
    def corrections(job_id: str):
        return Ok(correction_log(job_id))

    @app.post("/api/jobs/{job_id}/corrections")
    @locked(edit_lock)
    def correct(job_id: str, item: TrackCorrection):
        log = correction_log(job_id)
        if item.version != log["version"]:
            raise HTTPException(409, "Another correction was saved. Reload before editing.")
        track = raw_of(job_id).tracks.get(item.track_id)
        if not track or track["cls"] not in run.PEOPLE:
            raise HTTPException(404, "Unknown player track")
        if not item.reason.strip() or item.start > item.end or item.start not in track["frames"] or item.end not in track["frames"]:
            raise HTTPException(422, "Give a reason and choose a range starting and ending on this track.")
        for old in log["active"]:
            if item.start <= old["end"] and old["start"] <= item.end:
                if item.track_id == old["track_id"] or item.identity == old["identity"]:
                    raise HTTPException(409, "Overlapping track or player assignment. Undo the prior assignment or adjust the range.")
        event = dict(item.model_dump(exclude={"version"}), id=new_id(), recorded=now(), original_team=track["team"],
                     report_revision=freshness(analysis_or_409(job_id))["report_revision"])
        write_json(store.job_dir(job_id) / "corrections.json", [*log["events"], event])
        return Ok(correction_log(job_id))

    @app.post("/api/jobs/{job_id}/corrections/{event_id}/undo")
    @locked(edit_lock)
    def undo_correction(job_id: str, event_id: str):
        log = correction_log(job_id)
        if not any(event["id"] == event_id for event in log["active"]):
            raise HTTPException(409, "No active correction with this ID")
        event = dict(undo=event_id, id=new_id(), recorded=now())
        write_json(store.job_dir(job_id) / "corrections.json", [*log["events"], event])
        return Ok(correction_log(job_id))

    @app.get("/api/jobs/{job_id}/review")
    @locked(export.publication_lock)
    def review(job_id: str, start: int = Query(0, ge=0), limit: int = Query(600, ge=1, le=600), revision: Optional[str] = None):
        job = analysis_or_409(job_id)
        state = freshness(job)
        if not state["report_matches_calibration"] or (revision and state["report_revision"] != revision):
            raise HTTPException(409, "Measurements changed. Reload the analysis before reviewing this track.")
        out = out_dir(job_id)
        stop = min(start + limit, read_json(out / "manifest.json")["input"]["frames"])
        return Ok(dict(start=start, revision=state["report_revision"], frames=rawmod.review_frames(out, start, stop)))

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
    def job_frame(job_id: str, index: int = Query(0, ge=0), segment: Optional[int] = None, width: Optional[int] = Query(None, ge=64, le=1920)):
        job = job_or_404(job_id)
        if segment is not None:
            segs = (read_json(out_dir(job_id) / "report.json") or {}).get("camera", {}).get("segments", [])
            match = [s for s in segs if s["id"] == segment]
            if not match:
                raise HTTPException(404, "Unknown camera segment")
            index = match[0]["start"]
        try:
            return video_frame(job["video_id"], index, width)
        except KeyError:
            raise HTTPException(404, "The source video of this analysis was deleted")

    # ------------------------------------------------------------ calibration
    @app.post("/api/calibration/preview")
    def calibration_preview(payload: CalibrationPayload):
        return Ok(calibration_diagnostics(payload.model_dump()))

    @app.get("/api/jobs/{job_id}/calibration")
    def get_calibration(job_id: str):
        """Per shot: where the camera position is known, how many players it shows, and the saved calibration with its diagnostics."""
        job = analysis_or_409(job_id)
        saved = read_json(store.jobs / job_id / "calibrations.json") or {}
        rep = read_json(out_dir(job_id) / "report.json")
        raw = raw_of(job_id)
        camera, usable = raw.camera, raw.camera.usable
        people = np.zeros(len(camera.segments) + 1, int)
        for t in raw.tracks.values():
            if t["cls"] in run.PEOPLE and len(t["frames"]):
                f = np.asarray(t["frames"], int)
                people += np.bincount(camera.segment[f][usable[f]], minlength=len(people))[:len(people)]
        segments = []
        for s in rep["camera"]["segments"]:
            idx = np.arange(s["start"], s["end"] + 1)
            ok = usable[idx]
            edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            payload = saved.get(str(s["id"]))
            segments.append(dict(s, frames=int(len(idx)), usable_frames=int(ok.sum()), usable_ranges=[[int(idx[a]), int(idx[b - 1])] for a, b in zip(edges[::2], edges[1::2])],
                                 start_s=float(rep["timing"]["duration_s"] * s["start"] / max(rep["frame_count"], 1)),
                                 person_samples=int(people[s["id"]]), mean_people=float(people[s["id"]] / ok.sum()) if ok.sum() else None,
                                 saved_payload=payload, diagnostics=calibration_diagnostics(
                                     payload, camera, s["id"], (raw.width, raw.height), raw.pan_evidence) if payload else None,
                                 projection_reasons=rep["calibration"]["segments"].get(str(s["id"]))))
        try:
            demo = store.video_meta(job["video_id"]).get("demo_calibration")
        except KeyError:
            demo = None
        return Ok(dict(segments=segments, freshness=freshness(job), demo_payloads=demo, frame_size=[raw.width, raw.height],
                       camera_state_counts=rep["camera"]["state_counts"], statement=cal.STATEMENT, pairing_note=cal.PAIRING_NOTE))

    @app.post("/api/jobs/{job_id}/calibration/{segment}/preview")
    def preview_calibration(job_id: str, segment: int, payload: CalibrationPayload):
        """The same fit a save would store, with the pitch markings drawn back onto the clicked frame and one other frame of the shot."""
        analysis_or_409(job_id)
        return Ok(diagnostics_for(job_id, segment, payload.model_dump()))

    @app.put("/api/jobs/{job_id}/calibration/{segment}")
    @locked(edit_lock)
    def put_calibration(job_id: str, segment: int, payload: CalibrationPayload):
        job = analysis_or_409(job_id)
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        rep = read_json(out_dir(job_id) / "report.json")
        if segment not in [s["id"] for s in rep["camera"]["segments"]]:
            raise HTTPException(404, "Unknown camera segment")
        body = payload.model_dump(exclude={"probe_points", "view_frame"}, exclude_none=True)
        d = diagnostics_for(job_id, segment, body)
        if not d["ok"]:
            raise HTTPException(422, dict(code=d["code"], message=d["message"]))
        path = store.jobs / job_id / "calibrations.json"
        saved = read_json(path) or {}
        saved[str(segment)] = body
        write_json(path, saved)
        return Ok(dict(saved=True, segment=segment, diagnostics=d, freshness=freshness(job), reanalysis_needed=True))

    @app.delete("/api/jobs/{job_id}/calibration/{segment}")
    @locked(edit_lock)
    def delete_calibration(job_id: str, segment: int):
        job = analysis_or_409(job_id)
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        path = store.jobs / job_id / "calibrations.json"
        saved = read_json(path) or {}
        saved.pop(str(segment), None)
        write_json(path, saved)
        return Ok(dict(removed=segment, freshness=freshness(job), reanalysis_needed=True))

    @app.post("/api/jobs/{job_id}/reanalyse")
    @locked(edit_lock)
    def reanalyse(job_id: str):
        job = analysis_or_409(job_id)
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        payloads = read_json(store.jobs / job_id / "calibrations.json") or None
        rep = run.reanalyse(out_dir(job_id), payloads, pipeline_config(job["config"]), report_meta=report_metadata(payloads))
        return Ok(dict(report=rep, freshness=freshness(job), models_run=False))

    def queue_refinement(job_id, method):
        job = analysis_or_409(job_id)
        meta = video_or_404(job["video_id"])
        if not meta.get("authorisation_acknowledged"):
            raise HTTPException(403, "The source recording needs permission for processing.")
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        raw = out_dir(job_id) / "raw"
        has_pan = (raw / "pan.json").exists()
        if method == touchline.METHOD and not has_pan:
            raise HTTPException(409, "Choose a copy with camera drift correction first.")
        if (job.get("refinement") == touchline.METHOD or (raw / "touchline.json").exists()
                or (method != touchline.METHOD and (has_pan or job.get("refinement") == pan.METHOD))
                or (method == geometry.METHOD and (job.get("refinement") or (raw / "geometry.json").exists()))):
            raise HTTPException(409, "Choose the source analysis to avoid repeating a correction.")
        payloads = read_json(store.job_dir(job_id) / "calibrations.json")
        state = freshness(job)
        if not payloads or not state["report_matches_calibration"] or not read_json(out_dir(job_id) / "report.json")["has_movement_data"]:
            raise HTTPException(409, "Choose a calibrated analysis with current player measurements.")
        cfg = dict(job["config"], annotate=True)
        if state["annotated"]["fresh"]:
            cfg["layers"] = state["annotated"]["layers"]
        return Ok(mgr.submit("analysis", job["video_id"], cfg, parent_job=job_id, calibrations=payloads,
                             refinement=method), status_code=202)

    @app.post("/api/jobs/{job_id}/refine-geometry", status_code=202)
    @locked(edit_lock)
    def refine_geometry(job_id: str):
        return queue_refinement(job_id, geometry.METHOD)

    @app.post("/api/jobs/{job_id}/correct-pan", status_code=202)
    @locked(edit_lock)
    def correct_pan(job_id: str):
        return queue_refinement(job_id, pan.METHOD)

    @app.post("/api/jobs/{job_id}/refine-touchline", status_code=202)
    @locked(edit_lock)
    def refine_touchline(job_id: str):
        return queue_refinement(job_id, touchline.METHOD)

    # ------------------------------------------------------------ annotated video
    @app.post("/api/jobs/{job_id}/annotate", status_code=202)
    @locked(edit_lock)
    def annotate(job_id: str, req: AnnotateRequest = AnnotateRequest()):
        job = analysis_or_409(job_id)
        video_or_404(job["video_id"])
        if mgr.busy(job_id):
            raise HTTPException(409, "A job is using this analysis")
        if not freshness(job)["report_matches_calibration"]:
            raise HTTPException(409, "Reanalyse the current calibration before redrawing the video")
        return Ok(mgr.submit("annotate", job["video_id"], dict(layers=req.layers), parent_job=job_id), status_code=202)

    @app.get("/api/jobs/{job_id}/annotated")
    @locked(export.publication_lock)
    def annotated(job_id: str):
        job = analysis_or_409(job_id)
        path = out_dir(job_id) / "annotated.mp4"
        if not path.is_file():
            raise HTTPException(404, "No annotated video has been rendered for this analysis")
        f = freshness(job)["annotated"]
        return FileResponse(path, media_type="video/mp4", headers={"X-Annotated-Fresh": "true" if f["fresh"] else "false"})

    # ------------------------------------------------------------ experiments
    @app.post("/api/jobs/{job_id}/experiments", status_code=202)
    @locked(edit_lock)
    def experiment(job_id: str, req: ExperimentRequest):
        job = analysis_or_409(job_id)
        labels = set()
        for m in req.models:
            try:
                spec = jr.select_model(m.recipe, m.fold)
            except (ValueError, RuntimeError) as e:
                raise HTTPException(422, str(e))
            if not spec.path.is_file():
                raise HTTPException(422, f"The checkpoint for {spec.label} is not available on this machine")
            if spec.label in labels:
                raise HTTPException(422, "Choose distinct models or folds")
            labels.add(spec.label)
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
                          ("raw-camera-segments.json", "raw/camera_segments.json"), ("raw-pan.json", "raw/pan.json"),
                          ("raw-touchline.json", "raw/touchline.json")):
            if (out / rel).is_file():
                table[name] = out / rel
        return table

    @app.get("/api/jobs/{job_id}/artifacts")
    @locked(export.publication_lock)
    def artifacts(job_id: str):
        job = analysis_or_409(job_id)
        sums = read_json(out_dir(job_id) / "checksums.json") or {}
        fresh = freshness(job)
        return Ok([dict(name=n, size_bytes=p.stat().st_size, kind=p.suffix.lstrip("."), stale=artifact_stale(n, fresh),
                        sha256_at_generation=sums.get(p.relative_to(out_dir(job_id)).as_posix())) for n, p in artifact_table(job_id).items()])

    def artifact_stale(name, fresh):
        if name in ("annotated.mp4", "annotated_meta.json"):
            return not fresh["annotated"]["fresh"]
        return not name.startswith("raw-") and not fresh["report_matches_calibration"]

    @app.get("/api/jobs/{job_id}/artifacts/{name}")
    @locked(export.publication_lock)
    def artifact(job_id: str, name: str):
        job = analysis_or_409(job_id)
        table = artifact_table(job_id)
        if name not in table:
            raise HTTPException(404, "Unknown artifact")
        if artifact_stale(name, freshness(job)):
            raise HTTPException(409, "This export is out of date. Reanalyse or redraw before downloading it.")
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
