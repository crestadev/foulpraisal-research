"""Render the two game-8 diagnostic figures using saved aggregate tables only."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#146485", "#b04b2a", "#388350")
NUMBER = (("raw", "Raw"), ("temperature", "Temperature"), ("top_label_logistic", "Top-label logistic"))
READABILITY = (("inverse_confidence", "Inverse confidence"), ("confidence", "Confidence logistic"),
               ("probe", "Six-feature probe"))


def reliability(ax, records, names, ylabel):
    ax.plot([0,1], [0,1], color=".57", lw=1, ls="--")
    for (key, label), color in zip(names, COLORS):
        bins = [b for b in records[key]["bins"] if b["n"]]
        ax.plot([b["confidence"] for b in bins], [b["observed"] for b in bins], color=color, lw=1.2,
                marker="o", markersize=4, label=label)
    ax.set(xlabel="Mean predicted probability", ylabel=ylabel, xlim=(0,1), ylim=(0,1))
    ax.legend(fontsize=8)


def finish(fig, axes, title, path):
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(title, x=.04, ha="left", fontsize=15, weight="bold")
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=130, facecolor="white")
    plt.close(fig)


def plot(out):
    d = json.loads((out/"diagnostics.json").read_text())
    c = json.loads((out/"curves.json").read_text())
    with (out/"thresholds.csv").open(newline="") as stream:
        surface = [r for r in csv.DictReader(stream) if float(r["unreadable_below"]) == .35]
    fig, axes = plt.subplots(2,2,figsize=(10.4,7.8),layout="constrained")
    ax = axes[0,0]
    h = d["confidence"]
    for (key,label), color in zip((("known_correct","Correct number"),("known_wrong","Wrong number"),
                                    ("unreadable","Labeled unreadable")), COLORS):
        group = h["groups"][key]
        ax.stairs(np.array(group["histogram"])/group["n"], h["histogram_edges"], color=color, label=label, lw=1.7)
    for t in (.35,.60):
        ax.axvline(t,color=".45",ls=":",lw=1)
    ax.set(title="Five-frame winner confidence", xlabel="Maximum mean probability", ylabel="Fraction within group", xlim=(0,1))
    ax.legend(fontsize=8)
    curve = np.array(c["numeric_only"])
    ax = axes[0,1]
    ax.plot(curve[:,1],curve[:,2],color=COLORS[0],lw=2)
    ax.set(title="Selective accuracy of issued numbers",xlabel="Fraction of all tracks issued a number",
           ylabel="Correct among issued numbers",xlim=(0,1),ylim=(0,1))
    ax = axes[1,0]
    ax.set_title("Number calibration on 321 known tracks")
    reliability(ax, c["number_reliability"], NUMBER, "Observed winner accuracy")
    ax = axes[1,1]
    for key, label, color in zip(("coverage","known_numeric_coverage","accuracy"),
                                ("Decision coverage","Known numeric coverage","Whole-cohort accuracy"), COLORS):
        ax.plot([float(r["number_at_least"]) for r in surface],[float(r[key]) for r in surface],label=label,color=color)
    ax.axvline(.60,color=".45",ls=":",lw=1)
    ax.set(title="Historical unreadable cutoff fixed at 0.35",xlabel="Numeric acceptance threshold",
           ylabel="Fraction of relevant tracks",xlim=(.35,1),ylim=(0,1))
    ax.legend(fontsize=8)
    finish(fig,axes,"Number evidence and decision thresholds  |  Development game 8",out/"number-diagnostics.png")

    fig, axes = plt.subplots(1,3,figsize=(13.7,4.4),layout="constrained")
    auc, ap, cal = axes
    auc.plot([0,1],[0,1],color=".57",ls="--",lw=1)
    ap.axhline(d["unreadable"]/d["tracks"],color=".57",ls="--",lw=1,label="Observed prevalence")
    for (key, label), color in zip(READABILITY,COLORS):
        row = c["readability"][key]
        auc.plot(row["roc"]["fpr"],row["roc"]["tpr"],color=color,lw=1.4,label=f"{label} ({row['roc_auc']:.2f})")
        ap.step(row["pr"]["recall"],row["pr"]["precision"],where="post",color=color,lw=1.2,label=f"{label} ({row['average_precision']:.2f})")
    auc.set(title="ROC curve (AUC)",xlabel="False positive rate",ylabel="Unreadable recall",xlim=(0,1),ylim=(0,1.02))
    ap.set(title="Precision–recall (average precision)",xlabel="Unreadable recall",ylabel="Unreadable precision",xlim=(0,1),ylim=(0,1.02))
    for ax in [auc,ap]:
        ax.legend(fontsize=7.5)
    cal.set_title("Readability calibration")
    reliability(cal,c["readability"],READABILITY,"Observed fraction unreadable")
    finish(fig,axes,"Predicting the unreadable label  |  Five blocked folds in game 8",out/"readability-diagnostics.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("aggregate_directory",type=Path)
    plot(p.parse_args().aggregate_directory)
