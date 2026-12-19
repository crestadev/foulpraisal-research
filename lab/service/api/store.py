"""Local file-backed storage for videos, jobs and calibrations. No database, no accounts."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2

LAB = Path(__file__).resolve().parents[2]
ROOT = LAB.parent
ID_RE = re.compile(r"^[0-9a-f]{12}$")
ALLOWED_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    max_upload_mb: int
    host: str
    port: int
    max_match_mb: int | None = None

    @property
    def match_limit(self):
        return self.max_upload_mb if self.max_match_mb is None else self.max_match_mb


def load_settings():
    return Settings(Path(os.environ.get("FOULPRAISAL_LAB_DATA") or LAB / "data"), int(os.environ.get("FOULPRAISAL_MAX_UPLOAD_MB", "500")),
                    os.environ.get("FOULPRAISAL_HOST", "127.0.0.1"), int(os.environ.get("FOULPRAISAL_PORT", "8765")),
                    int(os.environ.get("FOULPRAISAL_MAX_MATCH_MB", os.environ.get("FOULPRAISAL_MAX_UPLOAD_MB", "8192"))))


def new_id():
    return uuid.uuid4().hex[:12]


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


_write_lock = threading.Lock()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock:
        tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
        os.replace(tmp, path)


def sha256_file(path, check=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            if check:
                check()
            h.update(block)
    return h.hexdigest()


def calibration_hash(payloads):
    """Identity of a set of per-segment calibrations. 'none' means uncalibrated."""
    if not payloads:
        return "none"
    return hashlib.sha256(json.dumps(payloads, sort_keys=True).encode()).hexdigest()[:16]


class Store:
    def __init__(self, settings):
        self.settings = settings
        self.videos = settings.data_dir / "videos"
        self.jobs = settings.data_dir / "jobs"
        self._preview_lock = threading.Lock()
        for d in (self.videos, self.jobs):
            d.mkdir(parents=True, exist_ok=True)

    # videos
    def video_dir(self, video_id):
        if not ID_RE.match(video_id or ""):
            raise KeyError(video_id)
        d = self.videos / video_id
        if not (d / "meta.json").is_file():
            raise KeyError(video_id)
        return d

    def video_meta(self, video_id):
        return read_json(self.video_dir(video_id) / "meta.json")

    def video_path(self, video_id):
        meta = self.video_meta(video_id)
        return self.video_dir(video_id) / f"source{meta['ext']}"

    def list_videos(self):
        return sorted((read_json(p / "meta.json") for p in self.videos.iterdir() if (p / "meta.json").is_file()), key=lambda m: m["created"], reverse=True)

    def delete_video(self, video_id):
        shutil.rmtree(self.video_dir(video_id))

    def preview_path(self, video_id):
        """H.264 proxy for browser playback. The analysed file is always the original upload."""
        d = self.video_dir(video_id)
        preview = d / "preview.mp4"
        with self._preview_lock:
            if not preview.is_file():
                import imageio_ffmpeg
                tmp = d / "preview.partial.mp4"
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(self.video_path(video_id)), "-vf",
                                "scale='min(1280,iw)':-2", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
                                str(tmp)], check=True)
                os.replace(tmp, preview)
        return preview

    # jobs
    def job_dir(self, job_id):
        if not ID_RE.match(job_id or ""):
            raise KeyError(job_id)
        d = self.jobs / job_id
        if not d.is_dir():
            raise KeyError(job_id)
        return d


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not ok or frames <= 0 or w <= 0 or h <= 0:
            return None
        return dict(frames=frames, fps=float(fps), width=w, height=h, duration_s=frames / fps if fps > 0 else None)
    finally:
        cap.release()


def read_frame_jpeg(path, index, quality=88, width=None):
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 <= index < max(total, 1):
            raise IndexError(f"frame {index} is outside 0..{total - 1}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise IndexError(f"frame {index} could not be decoded")
        if width and width < frame.shape[1]:
            frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    finally:
        cap.release()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")
