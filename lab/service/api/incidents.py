"""Local incident jobs use the same authorised video library and worker as match analysis."""
from __future__ import annotations

import time
from functools import lru_cache

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import foul
from .store import sha256_file, write_json

STAGES = ["load_v7c", "sample_views", "score_incident"]


class View(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    video_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    start: int = Field(ge=0, le=2**31 - 1)
    end: int = Field(ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def valid_window(self):
        foul.sample_indices(self.start, self.end)
        return self


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(default="", max_length=80)
    views: list[View] = Field(min_length=1, max_length=4)
    same_incident: bool = False

    @model_validator(mode="after")
    def grouped_views(self):
        if len(self.views) > 1 and not self.same_incident:
            raise ValueError("Confirm that all views show the same incident.")
        return self


def sources(store, views):
    seen = set()
    rows = []
    for i, view in enumerate(views, 1):
        meta = store.video_meta(view["video_id"])
        if not meta.get("authorisation_acknowledged") or meta["source_kind"] not in ("synthetic_demo", "user_upload"):
            raise PermissionError(f"View {i} has no authorisation to process.")
        if meta["source_kind"] == "synthetic_demo" and len(views) != 1:
            raise ValueError("Use the synthetic clip alone for a pipeline check.")
        if meta["sha256"] in seen:
            raise ValueError("Each view needs a different camera clip. Duplicate uploads are the same view.")
        seen.add(meta["sha256"])
        if view["end"] >= meta["frames"]:
            raise ValueError(f"View {i} ends after its last frame ({meta['frames'] - 1}).")
        rows.append(dict(**view, sha256=meta["sha256"], source_kind=meta["source_kind"],
                         samples=foul.sample_indices(view["start"], view["end"])))
    return rows


@lru_cache(maxsize=1)
def model_for(root, weights):
    return foul.V7c(root, weights)


def run_foul(mgr, job, control):
    import torch
    started = time.perf_counter()
    store, directory = mgr.store, mgr.store.jobs / job["id"]
    views = sources(store, job["config"]["views"])
    synthetic = views[0]["source_kind"] == "synthetic_demo"
    control.check()
    control.report("load_v7c", 0, 1)
    model = model_for(*foul.locations())
    control.report("load_v7c", 1, 1)
    features = []
    with torch.inference_mode():
        for i, row in enumerate(views):
            control.check()
            control.report("sample_views", i, len(views))
            path = store.video_path(row["video_id"])
            if not path.is_file() or sha256_file(path) != row["sha256"]:
                raise ValueError(f"View {i + 1} is missing or has changed since upload.")
            try:
                rgb = foul.sample(path, row["samples"], control.check)
            except ValueError as e:
                raise ValueError(f"View {i + 1}. {e}") from e
            control.check()
            features.append(model.feature(rgb))
            # Save the actual model inputs for inspection, in chronological order before normalisation.
            sheet = np.vstack([np.hstack(rgb[k:k + 4]) for k in range(0, foul.FRAMES, 4)])
            ok, data = cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("Could not render the sampled frames.")
            (directory / f"samples-{i}.jpg").write_bytes(data.tobytes())
            control.report("sample_views", i + 1, len(views))
        control.check()
        control.report("score_incident", 0, 1)
        result = foul.score(features, model.heads)
    if synthetic:
        result.update(label=None, foul_votes=None)
    control.check()
    result.update(schema="foulpraisal-incident/1", incident_id=job["id"], title=job["config"]["title"], views=views,
                  synthetic=synthetic, provenance=model.provenance, elapsed_s=time.perf_counter() - started,
                  notice="Synthetic pipeline check only. No decision." if synthetic else
                  "Advisory incident classification. Scores are uncalibrated. Human review is required.")
    write_json(directory / "incident.json", result)
    control.report("score_incident", 1, 1)
