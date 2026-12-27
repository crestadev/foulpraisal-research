"""Render the README's comparison charts from public records, without model access."""

import argparse
import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
NAVY, MUTED = "#112e47", "#465e75"
TEAL, BLUE, SLATE, ORANGE = "#007565", "#2a5bb2", "#697f97", "#b84b20"
RAIL = "#e5edf4"


def label(x, y, text, size=20, colour=NAVY, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>')


def bar(x, y, width, height, colour):
    return f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" rx="4" fill="{colour}"/>'


def panel(title, subtitle, height, elements):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
        f'viewBox="0 0 1000 {height}" role="img" aria-labelledby="title desc">',
        f"<title id=\"title\">{escape(title)}</title>",
        f"<desc id=\"desc\">{escape(subtitle)}</desc>",
        f'<rect x="1" y="1" width="998" height="{height - 2}" rx="16" fill="#f8fbfd" stroke="#d2e0e9"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        label(34, 45, title, 29, weight=700), label(34, 77, subtitle, 19, MUTED),
        *elements, "</g>", "</svg>", "",
    ])


def tracking():
    text = (ROOT / "lab/FOOTAGE.md").read_text(encoding="utf-8")
    section = text.split("### Referee follow-up on the same segment\n", 1)[1].split("\n## ", 1)[0]
    header = "| Diagnostic | Retained | Updated |"
    table = section.split(header, 1)[1].split("\n\n", 1)[0]
    counts = {name: (int(old), int(new)) for name, old, new in
              re.findall(r"^\| (.*?) \| (\d+) \| (\d+) \|$", table, flags=re.M)}
    key, = (k for k in counts if k.startswith("ID changes on the "))
    links = re.search(r"([\d,]+) adjacent links", key)[1]
    rows = [
        ("Gaps before an ID returns", counts["Gaps followed by the same ID returning"]),
        ("ID change flags", counts[key]),
        ("Player / official flags", counts["Of those, changes between player and official roles"]),
    ]
    parts = []
    for i, (metric, pair) in enumerate(rows):
        x = 34 + 320 * i
        parts.append(label(x, 127, metric, 20, weight=700))
        for j, (name, colour) in enumerate([("Earlier", SLATE), ("Updated", TEAL)]):
            y = 150 + 45 * j
            parts.extend([label(x, y + 17, name, 17, MUTED), bar(x + 82, y, 153, 20, RAIL),
                          bar(x + 82, y, 153 * pair[j] / max(1, *pair), 20, colour),
                          label(x + 277, y + 18, pair[j], 22, colour, 700, "end")])
    parts.append(label(34, 263, "Each pair has its own scale. Player / official flags are a subset of all ID change flags.", 18, MUTED))
    return panel("Tracking through gaps and changes of role",
                 f"Ajax v Utrecht   ·   14 seconds   ·   {links} shared links for ID checks   ·   Jersey recognition off",
                 292, parts)


def detection():
    result = json.loads((ROOT / "results/detection-validation-001/aggregate.json").read_text())
    valid = result["dataset"]["splits"]["valid"]
    boxes = valid["boxes"]
    columns = [("precision", 270, BLUE), ("recall", 638, TEAL)]
    parts = [label(34, 124, "Class", 20, weight=700), label(223, 124, "Boxes", 18, MUTED, 400, "end")]
    for metric, x, colour in columns:
        parts.append(label(x, 124, metric.capitalize(), 20, colour, 700))
    for i, name in enumerate(sorted(boxes, key=lambda k: -result["by_class"][k]["recall"])):
        y = 149 + i * 47
        parts.extend([label(34, y + 16, name.capitalize(), 20, weight=700),
                      label(223, y + 16, boxes[name], 19, MUTED, 400, "end")])
        for metric, x, colour in columns:
            value = result["by_class"][name][metric]
            parts.extend([bar(x, y, 233, 18, RAIL), bar(x, y, 233 * value, 18, colour),
                          label(x + 325, y + 16, f"{value:.1%}", 20, colour, 700, "end")])
    return panel("Which objects does the detector miss?",
                 f"YOLO26s   ·   {valid['images']} validation images   ·   {sum(boxes.values())} labelled boxes   ·   Bars span 0 to 100%",
                 342, parts)


def fouls():
    result = json.loads((ROOT / "results/validation-analysis-001/analysis.json").read_text())
    perf = result["performance"]
    parts = [label(34, 122, "Reference label", 19, weight=700),
             label(680, 122, "Correct", 19, TEAL, 700, "end"),
             label(817, 122, "Incorrect", 19, ORANGE, 700, "end"),
             label(958, 122, "Recall", 19, weight=700, anchor="end")]
    for i, key in enumerate(("no_foul", "foul")):
        row = perf["confusion_matrix"][i]
        n, correct = sum(row), row[i]
        stats = perf["per_class"][key]
        if n != stats["support"] or abs(correct / n - stats["recall"]) > 1e-9:
            raise ValueError("Confusion matrix and class report disagree")
        y = 207 - i * 60
        width = round(380 * correct / n)
        name = "Foul" if i else "No foul"
        parts.extend([label(34, y + 21, f"{name} ({n})", 21, weight=700),
                      bar(205, y, width, 28, TEAL), bar(205 + width, y, 380 - width, 28, ORANGE),
                      label(680, y + 21, correct, 22, TEAL, 700, "end"),
                      label(817, y + 21, n - correct, 22, ORANGE, 700, "end"),
                      label(958, y + 21, f"{correct / n:.1%}", 22, NAVY, 700, "end")])
    return panel("How often did the ensemble recognise each class?",
                 f"V7c   ·   {perf['n']} selected incidents   ·   Threshold {result['reference_threshold']:.2f}   ·   Each bar covers one reference class",
                 263, parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any chart is missing or stale")
    args = parser.parse_args()
    for name, draw in [("phase-6-tracking", tracking), ("detection-by-class", detection),
                       ("foul-replay", fouls)]:
        path = OUT / (name + ".svg")
        content = draw()
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Missing or stale chart: {path.name}")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
