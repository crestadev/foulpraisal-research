"""Render the head comparison from the published aggregate comparison and summaries only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = (("kit_and_number_in_fit_together", "Kit and number\nseen together"),
          ("kit_present_number_not_with_kit", "Kit seen, number\nnot with that kit"),
          ("kit_absent_number_in_fit", "Kit absent,\nnumber seen"),
          ("number_absent_from_fit", "Number absent\nfrom fitting"))


def plot(comparison, path, labels=("whole_number", "digits"), display=("Whole-number head", "Digit head"),
         title="Digit versus whole-number head on identical match-held-out folds  |  exposed release, development evidence"):
    d = json.loads(comparison.read_text())
    series = ((labels[0], display[0], "#9aa5b1"), (labels[1], display[1], "#146485"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    ax = axes[0]
    games = list(d["by_match"])
    for offset, (key, name, color) in enumerate(series):
        values = [d["by_match"][g]["five_frame_top1"][key] / d["by_match"][g]["five_frame_top1"]["n"] for g in games]
        pooled = d["pooled"]["all"]["5"]["top1"]
        values.append(pooled[key] / pooled["n"])
        bars = ax.bar([i + (offset - .5) * .38 for i in range(4)], values, .38, color=color, label=name)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + .01, f"{100 * v:.1f}", ha="center", fontsize=8)
    ax.set(title="Held-out five-frame top-1, epoch 15", ylabel="Known-number tracklets correct", ylim=(0, .5),
           xticks=range(4), xticklabels=[f"Game {g}" for g in games] + ["Pooled"])
    ax.legend(fontsize=8)
    ax = axes[1]
    for offset, (key, name, color) in enumerate(series):
        rows = [d["pooled"][g]["5"]["top1"] for g, _ in GROUPS]
        bars = ax.bar([i + (offset - .5) * .38 for i in range(len(GROUPS))], [r[key] / r["n"] for r in rows], .38, color=color)
        for bar, r in zip(bars, rows):
            ax.text(bar.get_x() + bar.get_width() / 2, r[key] / r["n"] + .01, f"{r[key]}/{r['n']}", ha="center", fontsize=7)
    ax.set(title="By exposure in fitting (pooled)", ylim=(0, .8), xticks=range(len(GROUPS)), xticklabels=[l for _, l in GROUPS])
    ax.tick_params(axis="x", labelsize=7.5)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title,
                 x=.01, ha="left", fontsize=12, weight="bold")
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--labels", default="whole_number,digits")
    p.add_argument("--display", default="Whole-number head,Digit head")
    p.add_argument("--title", default="Digit versus whole-number head on identical match-held-out folds  |  exposed release, development evidence")
    a = p.parse_args()
    plot(a.comparison, a.output, tuple(a.labels.split(",")), tuple(a.display.split(",")), a.title)
