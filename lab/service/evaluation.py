"""Locked, event-level evaluation of continuous broadcasts. All timestamps use the video clock."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROTOCOL = json.loads((Path(__file__).resolve().parents[1] / "protocols/full-match-001.json").read_text(encoding="utf-8"))
Code = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Event(Record):
    event_id: Code
    time_s: Seconds


class Half(Record):
    start_s: Seconds
    end_s: Seconds

    def contains(self, t):
        return self.start_s <= t < self.end_s


class Match(Record):
    match_id: Code
    video_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    sha256: Digest
    source_ref: Code
    permission_ref: Code
    annotation_ref: Code
    halves: list[Half] = Field(min_length=2, max_length=2)
    events: list[Event] = Field(max_length=500)

    @model_validator(mode="after")
    def complete(self):
        if any(h.end_s - h.start_s < PROTOCOL["minimum_half_s"] for h in self.halves):
            raise ValueError("Both regulation halves must span at least 45 minutes each.")
        if self.halves[0].end_s > self.halves[1].start_s:
            raise ValueError("Halves must be in time order and cannot overlap.")
        if any(not any(h.contains(e.time_s) for h in self.halves) for e in self.events):
            raise ValueError("Every reference event must be inside a scored half.")
        if (len({e.event_id.lower() for e in self.events}) != len(self.events)
                or len({e.time_s for e in self.events}) != len(self.events)):
            raise ValueError("Duplicate event identifier or timestamp in a match.")
        return self


class Cohort(Record):
    protocol: Literal["full-match-001"]
    cohort_id: Code
    split_audit_ref: Code
    prior_match_ids: list[Code]
    prior_video_sha256: list[Digest]
    authorised: bool
    match_disjoint_verified: bool
    blinded_complete_annotations: bool
    matches: list[Match] = Field(min_length=1, max_length=250)

    @model_validator(mode="after")
    def disjoint(self):
        if not (self.authorised and self.match_disjoint_verified and self.blinded_complete_annotations):
            raise ValueError("Authorisation, audited match independence and complete blind annotation are required.")
        ids = {m.match_id.lower() for m in self.matches}
        hashes = {m.sha256 for m in self.matches}
        if min(len(ids), len(hashes), len({m.video_id for m in self.matches})) != len(self.matches):
            raise ValueError("A match or recording occurs more than once.")
        if ids.intersection(i.lower() for i in self.prior_match_ids) or hashes.intersection(self.prior_video_sha256):
            raise ValueError("Match or source overlaps a prior partition.")
        return self


def align(events, alerts, tolerance):
    """Optimal non-crossing assignment on sorted timestamps, with one byte of traceback per cell.

    Crossing feasible pairs can be uncrossed without losing a pair or increasing absolute error.
    Work backwards so ties prefer the earliest pair, then the earliest remaining reference.
    """
    n, m = len(events), len(alerts)
    moves = [bytearray(m) for _ in range(n)]
    below = [(0, 0.0)] * (m + 1)
    for i in reversed(range(n)):
        row = [(0, 0.0)] * (m + 1)
        for j in reversed(range(m)):
            best, step = row[j + 1], 1
            if below[j] > best:
                best, step = below[j], 2
            error = abs(alerts[j]["time_s"] - events[i].time_s)
            if error <= tolerance + 1e-9:
                count, cost = below[j + 1]
                pair = (count + 1, cost - error)
                if pair >= best:
                    best, step = pair, 3
            row[j], moves[i][j] = best, step
        below = row
    i = j = 0
    while i < n or j < m:
        step = 1 if i == n else 2 if j == m else moves[i][j]
        yield events[i] if step != 1 else None, alerts[j] if step != 2 else None
        i += step != 1
        j += step != 2


def ratio(num, den):
    return num / den if den else None


def metrics(tp, fp, fn, seconds):
    return dict(tp=tp, fp=fp, fn=fn, seconds=seconds, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn), false_alerts_per_hour=fp * 3600 / seconds)


def score_match(match, alerts, tolerance):
    rows = []
    seconds = 0.0
    for number, half in enumerate(match.halves, 1):
        seconds += half.end_s - half.start_s
        events = sorted((e for e in match.events if half.contains(e.time_s)), key=lambda e: e.time_s)
        peaks = sorted((a for a in alerts if half.contains(a["time_s"])), key=lambda a: (a["time_s"], a["index"]))
        for event, peak in align(events, peaks, tolerance):
            delta = peak["time_s"] - event.time_s if event and peak else None
            rows.append(dict(match_id=match.match_id, half=number, outcome="TP" if event and peak else "FP" if peak else "FN",
                             event_id=event.event_id if event else None, reference_s=event.time_s if event else None,
                             window=peak["index"] if peak else None, alert_s=peak["time_s"] if peak else None,
                             score=peak["foul_score"] if peak else None, delta_s=delta))
    errors = [abs(r["delta_s"]) for r in rows if r["outcome"] == "TP"]
    tp = len(errors)
    fp = sum(r["outcome"] == "FP" for r in rows)
    return dict(match_id=match.match_id, **metrics(tp, fp, len(match.events) - tp, seconds),
                excluded_alerts=len(alerts) - tp - fp, mean_abs_error_s=ratio(sum(errors), tp)), rows


def pooled(matches):
    return metrics(*(sum(m[key] for m in matches) for key in ("tp", "fp", "fn", "seconds")))


def intervals(matches):
    """Resample whole matches, recomputing each pooled ratio. Retain the count of defined draws."""
    if len(matches) < 2:
        return None
    spec = PROTOCOL["bootstrap"]
    rng = np.random.default_rng(spec["seed"])
    counts = np.array([[m[k] for k in ("tp", "fp", "fn", "seconds")] for m in matches])
    # Batches bound memory for multi-season cohorts.
    pooled_draws = []
    for start in range(0, spec["draws"], 256):
        idx = rng.integers(len(matches), size=(min(256, spec["draws"] - start), len(matches)))
        pooled_draws.append(counts[idx].sum(axis=1))
    tp, fp, fn, seconds = np.concatenate(pooled_draws).T
    with np.errstate(invalid="ignore"):
        draws = dict(precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                     false_alerts_per_hour=fp * 3600 / seconds)
    result = {}
    for key, samples in draws.items():
        valid = samples[np.isfinite(samples)]
        bounds = np.percentile(valid, spec["percentiles"]).tolist() if len(valid) else None
        result[key] = dict(bounds=bounds, valid_draws=len(valid))
    return result


def evaluate(cohort, candidates):
    if set(candidates) != {m.match_id for m in cohort.matches}:
        raise ValueError("Exactly one candidate list is required for every registered match.")
    primary = PROTOCOL["primary_tolerance_s"]
    matches, ledger, sensitivity = [], [], []
    for tolerance in [primary, *PROTOCOL["sensitivity_tolerances_s"]]:
        summaries = []
        for match in cohort.matches:
            summary, rows = score_match(match, candidates[match.match_id], tolerance)
            summaries.append(summary)
            if tolerance == primary:
                ledger.extend(rows)
        if tolerance == primary:
            matches = summaries
        else:
            sensitivity.append(dict(tolerance_s=tolerance, **pooled(summaries)))
    total = pooled(matches)
    errors = [abs(r["delta_s"]) for r in ledger if r["outcome"] == "TP"]
    total.update(false_alerts_per_match=total["fp"] / len(matches), mean_abs_error_s=ratio(sum(errors), len(errors)),
                 excluded_alerts=sum(m["excluded_alerts"] for m in matches))
    return dict(primary=total, matches=matches, ledger=ledger, sensitivity=sensitivity, intervals=intervals(matches))
