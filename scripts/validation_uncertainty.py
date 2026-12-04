"""Conditional sampling uncertainty for the accepted V7c validation replay."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


REFERENCE_CSV_SHA256 = "c7775f97cbdc3001b171361f1316036bf40d61c6aa0e511de61a8a99cecdaf2f"
THRESHOLD = 0.5


def average_precision(hits: np.ndarray, misses: np.ndarray) -> float:
    """Area under the recall-step PR curve, in descending score-group order."""
    cumulative_hits = np.cumsum(hits)
    seen = cumulative_hits + np.cumsum(misses)
    precision = np.divide(cumulative_hits, seen, out=np.zeros(len(seen)), where=seen > 0)
    return float(np.dot(precision, hits) / hits.sum())


def metric_values(scores: np.ndarray, foul: np.ndarray, no_foul: np.ndarray) -> dict:
    """Compute metrics from class counts per unique score, sorted ascending."""
    positive = scores >= THRESHOLD
    tp, fn = foul[positive].sum(), foul[~positive].sum()
    tn, fp = no_foul[~positive].sum(), no_foul[positive].sum()
    foul_recall = tp / (tp + fn)
    no_foul_recall = tn / (tn + fp)
    foul_f1 = 2 * tp / (2 * tp + fp + fn)
    no_foul_f1 = 2 * tn / (2 * tn + fp + fn)
    # All no-foul examples with lower scores contribute a win; ties contribute half.
    wins = np.dot(foul, np.cumsum(no_foul) - 0.5 * no_foul)
    return {
        "balanced_accuracy": (foul_recall + no_foul_recall) / 2,
        "macro_f1": (foul_f1 + no_foul_f1) / 2,
        "roc_auc": wins / (foul.sum() * no_foul.sum()),
        "no_foul_precision": tn / (tn + fn) if tn + fn else np.nan,
        "no_foul_recall": no_foul_recall,
        "no_foul_f1": no_foul_f1,
        "no_foul_average_precision": average_precision(no_foul, foul),
        "foul_precision": tp / (tp + fp) if tp + fp else np.nan,
        "foul_recall": foul_recall,
        "foul_f1": foul_f1,
        "foul_average_precision": average_precision(foul[::-1], no_foul[::-1]),
    }


def bootstrap(labels: np.ndarray, scores: np.ndarray, draws: int, seed: int) -> dict:
    if draws < 2 or labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("Expected matching vectors and at least two bootstrap draws")
    if set(labels) != {0, 1} or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Both classes and finite probabilities in [0,1] are required")
    levels, bins = np.unique(scores, return_inverse=True)
    foul_bins = bins[labels == 1]
    no_foul_bins = bins[labels == 0]

    def summarize(foul: np.ndarray, no_foul: np.ndarray) -> dict:
        return metric_values(levels, np.bincount(foul, minlength=len(levels)),
                             np.bincount(no_foul, minlength=len(levels)))

    point = summarize(foul_bins, no_foul_bins)
    rng = np.random.Generator(np.random.PCG64(seed))
    replicates = {key: [] for key in point}
    for _ in range(draws):
        values = summarize(rng.choice(foul_bins, len(foul_bins), replace=True),
                           rng.choice(no_foul_bins, len(no_foul_bins), replace=True))
        for key, value in values.items():
            replicates[key].append(value)
    estimates = {}
    for key, value in point.items():
        finite = np.asarray(replicates[key])
        finite = finite[np.isfinite(finite)]
        lower, upper = np.quantile(finite, [0.025, 0.975], method="linear") if len(finite) else (None, None)
        estimates[key] = dict(estimate=value if np.isfinite(value) else None,
                              lower=lower, upper=upper, defined_draws=int(len(finite)))
    return estimates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("new_output", type=Path)
    args = parser.parse_args()
    csv_hash = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    if csv_hash != REFERENCE_CSV_SHA256:
        raise ValueError("Expected the accepted validation-replay-001 predictions")
    with args.predictions.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels = np.array([int(row["label"]) for row in rows])
    scores = np.array([float(row["p_foul"]) for row in rows])
    if any(row["status"] != "ok" for row in rows) or len({row["incident"] for row in rows}) != len(rows):
        raise ValueError("Expected one successful score per incident")
    draws, seed = 10000, 20261204
    result = {
        "experiment": "validation-replay-001", "input_csv_sha256": csv_hash,
        "method": "label-stratified incident percentile bootstrap, linear quantiles",
        "confidence_level": 0.95, "threshold": THRESHOLD,
        "draws": draws, "seed": seed, "generator": "PCG64", "numpy": np.__version__,
        "n_foul": int(sum(labels)), "n_no_foul": int(len(labels) - sum(labels)),
        "metrics": bootstrap(labels, scores, draws, seed),
    }
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.new_output.parent.mkdir(parents=True, exist_ok=True)
    with args.new_output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)


if __name__ == "__main__":
    main()
