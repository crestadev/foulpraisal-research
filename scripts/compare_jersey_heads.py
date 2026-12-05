"""Paired comparison of two fitted heads or recipes on identical folds, from private saved logits."""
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
COMPARATOR = lomo.ROOT / "experiments/jersey-digit-001/protocol.json"


def paired(a, b, names=("whole_number", "digits")):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    first, second = names
    return {"n": int(len(a)), first: int(a.sum()), second: int(b.sum()), "both": int((a & b).sum()),
            f"{second}_only": int((~a & b).sum()), f"{first}_only": int((a & ~b).sum()), "neither": int((~a & ~b).sum())}


def criteria(cfg, out, names, flags, ranks):
    """Registered outcomes. A digit-versus-whole-number study uses the head criteria, a colour study the unseen-kit criteria."""
    r = cfg["registered_criteria"]
    first, second = names
    pooled = out["pooled"]
    top1 = pooled["all"]["5"]["top1"]
    kit = pooled["kit_absent_number_in_fit"]["5"]["top1"]
    absent = pooled["number_absent_from_fit"]["5"]["top1"]
    diff = 100 * (top1[second] - top1[first]) / top1["n"]
    if "kit_absent_gain_points" not in r:
        gains = [out["by_match"][g]["five_frame_top1"] for g in lomo.GAMES]
        wins = sum(v[f"{second}_only"] > v[f"{first}_only"] for v in gains)
        return dict(primary=dict(pooled_difference_points=diff, required_points=r["primary_points"],
                                 matches_with_more_gains_than_losses=wins, required_matches=r["primary_matches"],
                                 met=diff >= r["primary_points"] and wins >= r["primary_matches"]),
                    absent_number=dict(correct=absent[second], tracklets=absent["n"], required_fraction=r["absent_fraction"],
                                       met=absent[second] >= r["absent_fraction"] * absent["n"]),
                    kit_absent_number_in_fit=dict(correct=kit[second], comparator_correct=kit[first], tracklets=kit["n"],
                                                  fraction=kit[second] / kit["n"], limit=r["kit_absent_fraction"],
                                                  shortcut_remains=kit[second] < r["kit_absent_fraction"] * kit["n"]))
    gain = 100 * (kit[second] - kit[first]) / kit["n"]
    per_match = {g: paired(ranks[g][first][1][flags[g]["kit_absent_number_in_fit"]] == 1,
                           ranks[g][second][1][flags[g]["kit_absent_number_in_fit"]] == 1, names) for g in lomo.GAMES}
    wins = sum(v[f"{second}_only"] > v[f"{first}_only"] for v in per_match.values())
    unseen_kit = dict(pooled_gain_points=gain, required_points=r["kit_absent_gain_points"], matches_with_more_gains_than_losses=wins,
                      required_matches=r["kit_absent_matches"], by_match=per_match,
                      met=gain >= r["kit_absent_gain_points"] and wins >= r["kit_absent_matches"])
    overall = dict(pooled_difference_points=diff, floor_points=r["overall_floor_points"], met=diff >= r["overall_floor_points"])
    return dict(unseen_kit=unseen_kit, overall_guard=overall,
                absent_number=dict(correct=absent[second], tracklets=absent["n"], required_fraction=r["absent_fraction"],
                                   met=absent[second] >= r["absent_fraction"] * absent["n"]),
                supported=bool(unseen_kit["met"] and overall["met"]))


def compare(args):
    cfg = json.loads(args.protocol.read_text())
    parent = json.loads(lomo.PROTOCOL.read_text())
    if not lomo.derived_from_parent(cfg, parent):
        raise ValueError("The protocol is not a registered change of the root parent")
    if cfg.get("comparator_protocol_sha256"):
        comparator = json.loads(COMPARATOR.read_text())
        if public_hash(comparator) != cfg["comparator_protocol_sha256"] or not lomo.same_except_identity(cfg, comparator):
            raise ValueError("The protocol differs from its comparator in more than the registered augmentation")
    names = tuple(args.labels.split(","))
    rows, _ = lomo.link(args.index, args.tracking, args.manifest)
    lomo.assign_teams(rows)
    by_id = {r["id"]: r for r in rows}
    folds = lomo.build_folds(rows, parent["seed"], parent["inner_fraction"])
    ranks = {game: {} for game in lomo.GAMES}
    flags = {}
    for game in lomo.GAMES:
        known, masks = exposure_groups(folds[game], by_id, parent)
        for name, run in zip(names, (args.first_run, args.second_run)):
            scores = load_scores(run / f"fold-{game}" / "scores.npz", by_id, folds[game])
            ranks[game][name] = np.array([[lomo.track_rank(scores[r["id"]], r, arm, 25) for r in known] for arm in (1, 5, 25)])
        flags[game] = {name: np.array([bool(keep(r)) for r in known]) for name, keep in masks.items()}
        flags[game]["all"] = np.ones(len(known), bool)
    first, second = names
    out = dict(study=cfg["id"], parent=parent["id"], protocol_sha256=public_hash(cfg), compared=list(names),
               scope="Same folds, initialization, head, budget, sampling draws and frame budgets. Only the registered difference varies",
               by_match={g: {"five_frame_top1": paired(ranks[g][first][1] == 1, ranks[g][second][1] == 1, names)}
                         for g in lomo.GAMES}, pooled={})
    for name in ["all"] + [k for k in flags["4"] if k != "all"]:
        row = {}
        for arm, arm_name in enumerate(("1", "5", "25")):
            a = np.concatenate([ranks[g][first][arm][flags[g][name]] for g in lomo.GAMES])
            b = np.concatenate([ranks[g][second][arm][flags[g][name]] for g in lomo.GAMES])
            row[arm_name] = dict(top1=paired(a == 1, b == 1, names), **{f"top{k}": paired(a <= k, b <= k, names) for k in KS[1:]})
        out["pooled"][name] = row
    out["registered_criteria"] = criteria(cfg, out, names, flags, ranks)
    write_new(args.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "tracking", "manifest", "protocol", "first_run", "second_run", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--labels", default="whole_number,digits")
    compare(p.parse_args())
