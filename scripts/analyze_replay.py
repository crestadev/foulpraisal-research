"""Analyze the accepted four-head validation replay and export an error review queue."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)


INPUT_HASH = "c7775f97cbdc3001b171361f1316036bf40d61c6aa0e511de61a8a99cecdaf2f"
SEEDS = [42, 123, 3407, 7]
CLASSES = ["no_foul", "foul"]
COLORS = ["#ae4f18", "#176483"]


def load_reference(path: Path) -> tuple:
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUT_HASH:
        raise ValueError("This analysis requires the accepted validation-replay-001 incident CSV")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["incident"] for row in rows]
    y = np.array([int(row["label"]) for row in rows])
    p = np.array([float(row["p_foul"]) for row in rows])
    views = np.array([int(row["views"]) for row in rows])
    heads = np.array([[float(row[f"p_seed_{seed}"]) for seed in SEEDS] for row in rows])
    if len(set(ids)) != len(rows) or any(row["status"] != "ok" for row in rows):
        raise ValueError("Expected a unique, scored row for every incident")
    np.testing.assert_allclose(p, heads.mean(axis=1), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(p >= 0.5, [int(row["decision"]) for row in rows])
    return ids, y, p, views, heads


def ratio(n: int, d: int):
    return float(n / d) if d else None


def performance(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    cm = confusion_matrix(y, p >= threshold, labels=[0, 1])
    classes = {}
    for k, name in enumerate(CLASSES):
        support, predicted, hits = int(cm[k].sum()), int(cm[:, k].sum()), int(cm[k, k])
        classes[name] = {
            "support": support, "predicted": predicted, "precision": ratio(hits, predicted),
            "recall": ratio(hits, support), "f1": ratio(2 * hits, support + predicted),
        }
    def macro(key):
        values = [r[key] for r in classes.values()]
        return float(np.mean(values)) if None not in values else None

    return {"n": len(y), "confusion_matrix": cm.tolist(), "per_class": classes,
            "balanced_accuracy": macro("recall"), "macro_f1": macro("f1"),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None}


def distribution(x: np.ndarray) -> dict:
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "mean": float(x.mean()),
            **dict(zip(["min", "p10", "p25", "median", "p75", "p90", "max"],
                       np.quantile(x, [0, .1, .25, .5, .75, .9, 1]).tolist()))}


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_figures(out: Path, y: np.ndarray, p: np.ndarray, metrics: dict) -> None:
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    def save(fig, name):
        fig.savefig(out / name, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.7, 4.0), layout="constrained")
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for a, b in np.ndindex(2, 2):
        proportion = cm[a, b] / cm[a].sum()
        ax.text(b, a, f"{cm[a,b]}\n({proportion:.1%})", ha="center", va="center",
                fontsize=15, color="white" if proportion > .55 else "#18252d")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No foul", "Foul"],
           yticklabels=["No foul", "Foul"], xlabel="Predicted class", ylabel="Manifest label",
           title="Validation confusion matrix · threshold 0.50")
    save(fig, "confusion-matrix.png")

    fig, ax = plt.subplots(figsize=(5.4, 4.2), layout="constrained")
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot([0, 1], [0, 1], "--", color="#8b9296", linewidth=1)
    ax.plot(fpr, tpr, color=COLORS[1], label=f"Foul ROC-AUC {metrics['roc_auc']:.3f}")
    ax.scatter(cm[0, 1]/cm[0].sum(), cm[1, 1]/cm[1].sum(), color="#252525", label="Threshold 0.50")
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="False positive rate", ylabel="True positive rate",
           title="Validation ROC curve")
    ax.legend(loc="lower right")
    save(fig, "roc.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True, layout="constrained")
    for k, ax in enumerate(axes):
        binary, score = y == k, (p if k else 1-p)
        precision, recall, _ = precision_recall_curve(binary, score)
        ax.step(recall, precision, where="post", color=COLORS[k],
                label=f"Average precision {average_precision_score(binary, score):.3f}")
        ax.axhline(binary.mean(), ls="--", color="#686d70", label=f"Prevalence {binary.mean():.3f}")
        ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", title=["No foul positive", "Foul positive"][k])
        ax.legend(loc="lower left", fontsize=9)
    axes[0].set_ylabel("Precision")
    fig.suptitle("Validation precision–recall curves")
    save(fig, "precision-recall.png")

    confidence = np.maximum(p, 1-p)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), layout="constrained")
    for k, name in enumerate(["No foul", "Foul"]):
        scores = p[y == k]
        axes[0].hist(scores, bins=np.linspace(0, 1, 11), weights=np.full(len(scores), 100/len(scores)),
                     histtype="step", linewidth=2.4, color=COLORS[k], label=f"{name} (n={len(scores)})")
    for correct, name, color in [(True, "Correct", "#146353"), (False, "Incorrect", "#a44528")]:
        scores = confidence[((p >= .5) == y) == correct]
        axes[1].hist(scores, bins=np.linspace(.5, 1, 11), weights=np.full(len(scores), 100/len(scores)),
                     histtype="step", linewidth=2.4, color=color, label=f"{name} (n={len(scores)})")
    for ax, title, xlabel in zip(axes, ["By manifest label", "By decision outcome"],
                                 ["Ensemble foul score", "Predicted-class confidence"]):
        ax.set(title=title, xlabel=xlabel, ylabel="Percentage within group")
        ax.legend(fontsize=9)
    fig.suptitle("Validation score distributions")
    save(fig, "score-distributions.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incidents", type=Path)
    parser.add_argument("output", type=Path, help="New directory for aggregate outputs")
    parser.add_argument("private_errors", type=Path, help="New private CSV for incident review")
    args = parser.parse_args()
    ids, y, p, views, heads = load_reference(args.incidents)
    if args.output.exists() or args.private_errors.exists():
        parser.error("Choose fresh output paths to preserve prior analyses")
    args.output.mkdir(parents=True)
    args.private_errors.parent.mkdir(parents=True, exist_ok=True)
    decision = p >= .5
    confidence = np.maximum(p, 1-p)
    votes = (heads >= .5).sum(axis=1)
    span = np.ptp(heads, axis=1)
    correct = y == decision
    split = (votes != 0) & (votes != 4)
    scores = performance(y, p)
    report = []
    for k, name in enumerate(CLASSES):
        row = scores["per_class"][name]
        row["average_precision"] = float(average_precision_score(y == k, p if k else 1-p))
        report.append({"class": name, **row})
    write_csv(args.output/"classification-report.csv", report)
    # Undetermined precision for a never-predicted class is emitted as a blank.
    thresholds = []
    for t in np.arange(1, 20)/20:
        m = performance(y, p, t)
        thresholds.append({"threshold": t, "balanced_accuracy": m["balanced_accuracy"],
                           "macro_f1": m["macro_f1"], **{
                               f"{c}_{metric}": v for c, row in m["per_class"].items()
                               for metric, v in row.items() if metric != "support"}})
    write_csv(args.output/"validation-thresholds.csv", thresholds)
    groups = {"all": np.ones(len(y), dtype=bool), "correct": correct, "incorrect": ~correct,
              "true_no_foul": y == 0, "true_foul": y == 1,
              "missed_foul": (y == 1) & ~decision, "false_foul": (y == 0) & decision}
    profiles = {}
    for name, ix in groups.items():
        profiles[name] = {"score": distribution(p[ix]), "confidence": distribution(confidence[ix]),
                          "head_range": distribution(span[ix]), "confidence_ge_90": int((confidence[ix] >= .9).sum()),
                          "votes_split": int(split[ix].sum()), "votes_tied": int((votes[ix] == 2).sum()),
                          "view_counts": {str(n): int((views[ix] == n).sum()) for n in sorted(set(views))}}
    pairs = []
    for a, b in combinations(range(len(SEEDS)), 2):
        pairs.append({"seed_a": SEEDS[a], "seed_b": SEEDS[b],
                      "different_decisions": int(((heads[:, a] >= .5) != (heads[:, b] >= .5)).sum()),
                      "mean_absolute_score_difference": float(np.abs(heads[:, a]-heads[:, b]).mean())})
    review = []
    for i in np.argsort(-confidence, kind="stable"):
        if not correct[i]:
            review.append({"incident": ids[i], "error_type": "missed_foul" if y[i] else "false_foul",
                           "label": int(y[i]), "decision": int(decision[i]), "views": int(views[i]),
                           "p_foul": p[i], "confidence": confidence[i], "heads_voting_foul": int(votes[i]),
                           **{f"p_seed_{seed}": heads[i, k] for k, seed in enumerate(SEEDS)}})
    write_csv(args.private_errors, review)
    summary = {"source_run": "validation-replay-001", "source_csv_sha256": INPUT_HASH,
               "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__, "sklearn": sklearn.__version__},
               "reference_threshold": 0.5, "performance": scores, "profiles": profiles,
               "by_views": {str(n): performance(y[views == n], p[views == n]) for n in sorted(set(views))},
               "vote_counts": {str(n): int((votes == n).sum()) for n in range(5)},
               "errors_unanimous": int((~correct & ~split).sum()), "head_pairs": pairs}
    (args.output/"analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    plot_figures(args.output, y, p, scores)


if __name__ == "__main__":
    main()
