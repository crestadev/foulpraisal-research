"""Paired comparison of the digit and whole-number heads on identical folds, from private saved logits."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import jersey_lomo as lomo
    from .build_jersey_cohort import public_hash, write_new
    from .summarize_jersey_lomo import exposure_groups, load_scores
else:
    import jersey_lomo as lomo
    from build_jersey_cohort import public_hash, write_new
    from summarize_jersey_lomo import exposure_groups, load_scores

KS = (1, 3, 5, 10)


def paired(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return dict(n=int(len(a)), whole_number=int(a.sum()), digits=int(b.sum()), both=int((a & b).sum()),
                digits_only=int((~a & b).sum()), whole_number_only=int((a & ~b).sum()), neither=int((~a & ~b).sum()))


def compare(args):
    cfg = json.loads(args.protocol.read_text())
    parent = json.loads(lomo.PROTOCOL.read_text())
    if not lomo.derived_from_parent(cfg, parent):
        raise ValueError("The digit protocol is not a head-only change of the registered parent")
    rows, _ = lomo.link(args.index, args.tracking, args.manifest)
    lomo.assign_teams(rows)
    by_id = {r["id"]: r for r in rows}
    folds = lomo.build_folds(rows, parent["seed"], parent["inner_fraction"])
    ranks = {game: {} for game in lomo.GAMES}
    flags = {game: {} for game in lomo.GAMES}
    for game in lomo.GAMES:
        known, masks = exposure_groups(folds[game], by_id, parent)
        for head, run in (("whole_number", args.whole_number_run), ("digits", args.digit_run)):
            scores = load_scores(run / f"fold-{game}" / "scores.npz", by_id, folds[game])
            ranks[game][head] = np.array([[lomo.track_rank(scores[r["id"]], r, arm, 25) for r in known] for arm in (1, 5, 25)])
        flags[game] = {name: np.array([bool(keep(r)) for r in known]) for name, keep in masks.items()}
        flags[game]["all"] = np.ones(len(known), bool)
    out = dict(study=cfg["id"], parent=parent["id"], protocol_sha256=public_hash(cfg),
               scope="Same folds, initialization, recipe, budget, sampling draws and frame budgets. Only the output head and its loss differ",
               by_match={}, pooled={})
    names = ["all"] + [k for k in flags["4"] if k != "all"]
    for game in lomo.GAMES:
        out["by_match"][game] = {"five_frame_top1": paired(ranks[game]["whole_number"][1] == 1, ranks[game]["digits"][1] == 1)}
    for name in names:
        row = {}
        for arm, arm_name in enumerate(("1", "5", "25")):
            a = np.concatenate([ranks[g]["whole_number"][arm][flags[g][name]] for g in lomo.GAMES])
            b = np.concatenate([ranks[g]["digits"][arm][flags[g][name]] for g in lomo.GAMES])
            row[arm_name] = dict(top1=paired(a == 1, b == 1), **{f"top{k}": paired(a <= k, b <= k) for k in KS[1:]})
        out["pooled"][name] = row
    p = out["pooled"]["all"]["5"]["top1"]
    gains = {g: out["by_match"][g]["five_frame_top1"] for g in lomo.GAMES}
    absent = out["pooled"]["number_absent_from_fit"]["5"]["top1"]
    kit_absent = out["pooled"]["kit_absent_number_in_fit"]["5"]["top1"]
    r = cfg["registered_criteria"]
    out["registered_criteria"] = dict(
        primary=dict(pooled_difference_points=100 * (p["digits"] - p["whole_number"]) / p["n"],
                     required_points=r["primary_points"],
                     matches_with_more_gains_than_losses=sum(v["digits_only"] > v["whole_number_only"] for v in gains.values()),
                     required_matches=r["primary_matches"],
                     met=100 * (p["digits"] - p["whole_number"]) / p["n"] >= r["primary_points"]
                     and sum(v["digits_only"] > v["whole_number_only"] for v in gains.values()) >= r["primary_matches"]),
        absent_number=dict(digits_correct=absent["digits"], tracklets=absent["n"], required_fraction=r["absent_fraction"],
                           met=absent["digits"] >= r["absent_fraction"] * absent["n"]),
        kit_absent_number_in_fit=dict(digits_correct=kit_absent["digits"], whole_number_correct=kit_absent["whole_number"],
                                      tracklets=kit_absent["n"], digits_fraction=kit_absent["digits"] / kit_absent["n"],
                                      shortcut_remains=kit_absent["digits"] < r["kit_absent_fraction"] * kit_absent["n"],
                                      limit=r["kit_absent_fraction"]))
    write_new(args.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "tracking", "manifest", "protocol", "whole_number_run", "digit_run", "output"):
        p.add_argument(name, type=Path)
    compare(p.parse_args())
