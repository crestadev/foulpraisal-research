"""Read-only access to the repository's research records. Nothing here writes to them."""
from __future__ import annotations

from pathlib import Path

from .store import LAB, ROOT, read_json

DOC_GLOBS = ["README.md", "ROADMAP.md", "docs/*.md", "docs/manuscripts/*.md", "experiments/*/results.md", "experiments/*/protocol.md", "lab/LIMITATIONS.md",
             "lab/FOOTAGE.md"]
FIGURE_GLOBS = ["results/**/*.png", "docs/figures/*.svg", "docs/figures/*.png"]
STUDIES = {"whole_number": "jersey-lomo-001", "digit_head": "jersey-digit-001", "colour_augmented_digit_head": "jersey-colour-001"}


def _title(path):
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[:30]:
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return path.stem


def documents():
    seen, out = set(), []
    for pattern in DOC_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_file() and rel not in seen:
                seen.add(rel)
                out.append(dict(id=rel, title=_title(p), kind="manuscript" if "manuscripts" in rel else "protocol" if rel.endswith("protocol.md") else
                                "results" if rel.endswith("results.md") else "limitations" if "LIMITATIONS" in rel or "FOOTAGE" in rel else "document"))
    return out


def resolve(rel, globs):
    """A whitelisted file inside the repository, never anything else."""
    target = (ROOT / rel).resolve()
    if ROOT.resolve() not in target.parents or not target.is_file():
        raise KeyError(rel)
    allowed = {p.resolve() for g in globs for p in ROOT.glob(g)}
    if target not in allowed:
        raise KeyError(rel)
    return target


def figures():
    return [dict(id=p.relative_to(ROOT).as_posix(), title=p.parent.name + " / " + p.stem.replace("-", " "))
            for g in FIGURE_GLOBS for p in sorted(ROOT.glob(g)) if p.is_file()]


def benchmarks():
    """Published five-frame top-1 counts by exposure of the kit and number in fitting, from the committed summaries."""
    rows = []
    for recipe, study in STUDIES.items():
        summary = read_json(ROOT / "results" / study / "summary.json")
        for fold, data in (summary or {}).get("folds", {}).items():
            for group, arms in data.get("epoch15", {}).get("exposure", {}).items():
                if "5" in arms:
                    rows.append(dict(recipe=recipe, held_out_match=fold, exposure_group=group, tracklets=arms["5"]["n"], top1_correct=arms["5"]["top1"],
                                     top1_fraction=arms["5"]["top1"] / arms["5"]["n"] if arms["5"]["n"] else None))
    return dict(kind="published development evidence",
                note="Counts from the committed result summaries (five rank-uniform frames, mean probability, known-number tracklets). "
                     "These matches belong to the release the historical classifier was fitted on. They are not independent validation and "
                     "are unrelated to any video analysed in the lab.", rows=rows)
