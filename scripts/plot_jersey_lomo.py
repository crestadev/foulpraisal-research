"""Render the leave-one-match-out comparison from the published aggregate summary only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"4": "#146485", "6": "#b04b2a", "9": "#388350"}
GROUPS = (("kit_and_number_in_fit_together", "Kit and number\nseen together"),
          ("kit_present_number_not_with_kit", "Kit seen, number\nnot with that kit"),
          ("kit_absent_number_in_fit", "Kit absent,\nnumber seen"),
          ("number_absent_from_fit", "Number absent\nfrom fitting"))


DEFAULT_TITLE = "Historical jersey recipe refit with one match held out  |  exposed release, development evidence"


def plot(summary, path, title=DEFAULT_TITLE):
    d = json.loads(summary.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    ax = axes[0]
    for game, fold in d["folds"].items():
        log = fold["epoch_log"]
        x = [r["epoch"] for r in log]
        ax.plot(x, [r["inner_five_frame_top1"] for r in log], color=COLORS[game], lw=1.6, label=f"Game {game} same-match holdout")
        ax.plot(x, [r["held_out_five_frame_top1"] for r in log], color=COLORS[game], lw=1.6, ls="--", label=f"Game {game} held-out match")
    ax.axhline(d["headline"]["adequacy_gate"]["threshold"], color=".5", ls=":", lw=1)
    ax.set(title="Five-frame top-1 by epoch", xlabel="Epoch", ylabel="Known-number tracklets correct", ylim=(0, 1))
    ax.legend(fontsize=7, loc="center right")
    ax = axes[1]
    labels = [f"Game {g}" for g in d["folds"]] + ["Mean"]
    for offset, (arm, name, color) in enumerate((("1", "One frame", "#9aa5b1"), ("5", "Five frames", "#146485"), ("25", "25 frames", "#b04b2a"))):
        values = [f["epoch15"]["held_out"][arm]["top1"] / f["epoch15"]["held_out"][arm]["n"] for f in d["folds"].values()]
        values.append(sum(values) / len(values))
        ax.bar([i + (offset - 1) * .27 for i in range(4)], values, .27, color=color, label=name)
    ax.set(title="Held-out match, epoch 15", ylabel="Known-number tracklets correct", ylim=(0, 1), xticks=range(4), xticklabels=labels)
    ax.legend(fontsize=8)
    ax = axes[2]
    pooled = d["pooled"]
    five = [pooled[key]["5"] for key, _ in GROUPS]
    rates = [c["top1"] / c["n"] for c in five]
    bars = ax.bar(range(len(GROUPS)), rates, color=["#388350", "#146485", "#b04b2a", "#9aa5b1"])
    for bar, c in zip(bars, five):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .015, f"{c['top1']}/{c['n']}", ha="center", fontsize=8)
    ax.set(title="Held-out five-frame top-1 by exposure (pooled)", ylim=(0, 1), xticks=range(len(GROUPS)),
           xticklabels=[label for _, label in GROUPS])
    ax.tick_params(axis="x", labelsize=7.5)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title,
                 x=.01, ha="left", fontsize=13, weight="bold")
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--title", default=DEFAULT_TITLE, help="Study-specific figure title")
    a = p.parse_args()
    plot(a.summary, a.output, a.title)
