"""Descriptive comparisons on matching tracks, without ground truth."""
from itertools import combinations


def primary_budget(budgets):
    return next((key for key in ("5", "1", "25", "full") if key in budgets), None)


def compare_budget(models, budget):
    available = {}
    for model in models:
        tracks = {}
        for tid, track in model["tracks"].items():
            result = track["arms"].get(budget)
            if result and result.get("status") in ("number", "abstain", "unreadable") and result.get("candidate_number") is not None:
                tracks[tid] = {k: result.get(k) for k in ("status", "number", "candidate_number", "confidence")}
        available[model["label"]] = tracks

    pairs, compared = {}, set()
    for a, b in combinations(available, 2):
        left, right = available[a], available[b]
        common = left.keys() & right.keys()
        compared.update(common)
        pairs[f"{a} vs {b}"] = dict(
            tracks=len(common),
            same_candidate=sum(left[t]["candidate_number"] == right[t]["candidate_number"] for t in common),
            same_status=sum(left[t]["status"] == right[t]["status"] for t in common))

    disagreements = []
    for tid in sorted(compared, key=int):
        by = {label: tracks[tid] for label, tracks in available.items() if tid in tracks}
        candidates = {r["candidate_number"] for r in by.values()}
        statuses = {r["status"] for r in by.values()}
        if len(candidates) > 1 or len(statuses) > 1:
            disagreements.append(dict(track_id=int(tid), by_model=by, candidate_differs=len(candidates) > 1, status_differs=len(statuses) > 1))
    return dict(compared_tracks=len(compared), disagreements=disagreements, pairwise_agreement=pairs)
