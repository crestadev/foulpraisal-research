"""Register the complete reference set before scoring. Keep labels out of the Phase 4 scanner."""
from __future__ import annotations

import csv
import hashlib
import json
import time

from .. import evaluation, foul, spotting
from ..pipeline.run import Control
from . import scans
from .store import ROOT, read_json, write_json

STAGES = ["verify_cohort", "scan_matches", "match_events"]
EXPORTS = {"events": "events.csv", "matches": "matches.csv"}
EVENT_FIELDS = ["match_id", "half", "outcome", "event_id", "reference_s", "window", "alert_s", "score", "delta_s"]


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def registration(cohort):
    """Only identifiers and digests appear in the general job list."""
    files = ["lab/service/" + f for f in ("foul.py", "spotting.py", "evaluation.py", "api/evaluations.py",
                                          "api/scans.py", "api/incidents.py", "pipeline/movement.py")]
    files.extend(["scripts/replay_validation.py", "docs/recovery.json"])
    sources = {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in files}
    return dict(title=cohort.cohort_id, cohort_sha256=digest(cohort.model_dump()),
                protocol_sha256=digest(evaluation.PROTOCOL), code_sha256=digest(sources),
                matches=[dict(match_id=m.match_id, video_id=m.video_id, sha256=m.sha256) for m in cohort.matches])


def locked_cohort(store, job):
    path = store.jobs / job["id"] / "cohort.json"
    cohort = evaluation.Cohort.model_validate(read_json(path))
    if registration(cohort) != job["config"]:
        raise ValueError("The registered cohort, protocol or evaluation code changed. Cannot resume this run.")
    return cohort


def check_sources(mgr, cohort, retry=None):
    """Check the supplied exclusion inventory and known Lab history. External evidence still needs human audit."""
    if spotting.RULE != evaluation.PROTOCOL["rule"]:
        raise ValueError("The scanner differs from the frozen protocol.")
    ids = {m.match_id.lower() for m in cohort.matches}
    hashes = {m.sha256 for m in cohort.matches}
    for match in cohort.matches:
        meta = mgr.store.video_meta(match.video_id)
        scans.check_video(meta)
        if meta["source_kind"] != "user_upload" or meta["sha256"] != match.sha256:
            raise ValueError(f"{match.match_id} needs the original authorised recording with its registered hash.")
        # Even at the maximum possible frame spacing compatible with uninterrupted coverage,
        # a short clip cannot cover two complete regulation halves.
        if meta["frames"] * spotting.MAX_GAP_S < sum(h.end_s - h.start_s for h in match.halves):
            raise ValueError(f"{match.match_id} has too few frames to cover both halves.")
    library = {v["id"]: v["sha256"] for v in mgr.store.list_videos()}
    for job in mgr.list():
        cfg = job["config"]
        if job["type"] == "foul_evaluation":
            if retry and cfg == retry["config"] and job["status"] in ("failed", "cancelled"):
                continue
            if (cfg["title"].lower() == cohort.cohort_id.lower()
                    or any(m["match_id"].lower() in ids or m["sha256"] in hashes for m in cfg["matches"])):
                raise ValueError("Cohort, match or recording already registered. Retry the original failed job.")
        elif job["type"] in ("foul", "foul_scan"):
            videos = [v["video_id"] for v in cfg["views"]] if job["type"] == "foul" else [job["video_id"]]
            if any(library.get(vid) in hashes for vid in videos):
                raise ValueError("A recording was already submitted for foul scoring. Use unseen matches.")


def check_scan(match, scan):
    if (scan["synthetic"] or scan["video_id"] != match.video_id or scan["sha256"] != match.sha256
            or scan["rule"] != evaluation.PROTOCOL["rule"]):
        raise ValueError(f"{match.match_id} does not match the registered input and scanner.")
    provenance = scan["provenance"]
    replay, inventory = foul.reference(), foul.inventory()
    names = [f"using_models/foul/ensemble/seed_{seed}_best.pt" for seed in replay.SEEDS]
    if (provenance.get("model") != evaluation.PROTOCOL["model"] or provenance.get("dtype") != "float32"
            or provenance.get("backbone_sha256") != foul.BACKBONE_SHA256
            or provenance.get("model_source_lf_sha256") != replay.MODEL_HASH
            or provenance.get("checkpoints") != {k: inventory[k] for k in names}):
        raise ValueError("Model provenance differs from the frozen V7c ensemble.")
    coverage = scan["coverage"]
    for half in match.halves:
        if half.end_s > coverage["duration_s"] + 1e-6:
            raise ValueError(f"{match.match_id} ends before its registered final whistle.")
        if any(g["from_s"] < half.end_s and g["to_s"] > half.start_s for g in coverage["gaps"]):
            raise ValueError(f"{match.match_id} has a timestamp gap within play.")
        # Union of scored time ranges, independent of how many windows or frames overlap.
        cursor = half.start_s
        for w in scan["windows"]:
            if w["start_s"] > cursor + 1e-6:
                break
            cursor = max(cursor, w["end_s"])
        if cursor < half.end_s - 1e-6:
            raise ValueError(f"{match.match_id} has incomplete in-half scan coverage.")


def recording_record(match, scan):
    return dict(match_id=match.match_id, video_id=match.video_id, sha256=match.sha256,
                scan_sha256=digest(scan), coverage=scan["coverage"], windows=len(scan["windows"]),
                provenance=scan["provenance"])


def write_report(directory, report):
    for name, rows in (("events", report["ledger"]), ("matches", report["matches"])):
        with (directory / EXPORTS[name]).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=EVENT_FIELDS if name == "events" else list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(directory / "evaluation.json", report)


def run_evaluation(mgr, job, control):
    started = time.perf_counter()
    directory = mgr.store.jobs / job["id"]
    control.report("verify_cohort", 0, 1)
    cohort = locked_cohort(mgr.store, job)
    control.report("verify_cohort", 1, 1)
    candidates, records = {}, []
    for i, match in enumerate(cohort.matches):
        control.check()
        control.report("scan_matches", i, len(cohort.matches))
        # Map per-window progress into one monotone cohort bar and share cancellation with the worker.
        def progress(stage, done, total):
            if stage == "scan_windows" and total:
                control.report("scan_matches", i * total + done, len(cohort.matches) * total)

        child = Control(progress)
        child.cancel_event = control.cancel_event
        scan = scans.scan_recording(mgr.store, match.video_id, child)
        check_scan(match, scan)
        candidates[match.match_id] = [scan["windows"][j] for j in scan["candidate_indices"]]
        write_json(directory / f"scan-{match.video_id}.json", scan)
        records.append(recording_record(match, scan))
        control.report("scan_matches", i + 1, len(cohort.matches))
    control.check()
    control.report("match_events", 0, 1)
    results = evaluation.evaluate(cohort, candidates)
    control.check()
    report = dict(schema="foulpraisal-evaluation/1", evaluation_id=job["id"], registered_at=job["created"],
                  registration=job["config"], protocol=evaluation.PROTOCOL, recordings=records, **results,
                  elapsed_s=time.perf_counter() - started,
                  notice="Source permissions, blind annotation and match independence require external verification. "
                         "A single match cannot estimate between-match uncertainty.")
    write_report(directory, report)
    control.report("match_events", 1, 1)
