"""Verify the three registered leave-one-match-out folds and publish aggregate epoch-15 results."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import jersey_lomo as lomo
    from .build_jersey_cohort import public_hash, write_new
    from .index_jersey_archive import sha
else:
    import jersey_lomo as lomo
    from build_jersey_cohort import public_hash, write_new
    from index_jersey_archive import sha

ARMS = (1, 5, 25)


def check_log(log, epochs):
    if [r["epoch"] for r in log] != list(range(1, epochs + 1)):
        raise ValueError("Epoch log is incomplete or out of order")
    return log


def rate(counts):
    return counts["top1"] / counts["n"] if counts["n"] else None


def add(total, counts):
    for key, value in counts.items():
        total[key] = total.get(key, 0) + value
    return total


def verify(game, run, summary, cfg, rows_hash, protocol_hash):
    folder = run / f"fold-{game}"
    epochs = cfg["training"]["epochs"]
    if (summary["fold"], summary["study"], summary["protocol_sha256"], summary["roster_sha256"]) != (
            game, cfg["id"], protocol_hash, rows_hash):
        raise ValueError("Fold summary was produced under a different specification")
    check_log(summary["epochs"], epochs)
    saved = [json.loads(line) for line in (folder / "epochs.jsonl").read_text(encoding="utf-8").splitlines()]
    if saved != summary["epochs"]:
        raise ValueError("Per-epoch log differs from the fold summary")
    weights = [folder / f"weights-epoch-{e:02d}.pt" for e in range(1, epochs + 1)]
    if any(not w.is_file() or w.stat().st_size == 0 for w in weights) or not (folder / "state.pt").is_file():
        raise ValueError("Missing per-epoch weights or resumable state")
    return sha(weights[-1])


def groups(seen):
    return {
        "number_in_fit": lambda r: seen[r["id"]]["number_in_fit"],
        "number_absent_from_fit": lambda r: not seen[r["id"]]["number_in_fit"],
        "kit_absent_number_in_fit": lambda r: not seen[r["id"]]["kit_in_fit"] and seen[r["id"]]["number_in_fit"],
        "kit_present_number_in_fit": lambda r: seen[r["id"]]["kit_in_fit"] and seen[r["id"]]["number_in_fit"],
        "kit_and_number_in_fit_together": lambda r: seen[r["id"]]["kit_number_in_fit"],
        "kit_present_number_not_with_kit": lambda r: seen[r["id"]]["kit_in_fit"] and not seen[r["id"]]["kit_number_in_fit"],
    }


def exposure_groups(fold, by_id, cfg):
    fit = [by_id[k] for k in fold["fit"]]
    known = [by_id[k] for k in fold["held_out"] if by_id[k]["label"] != -1]
    return known, groups({r["id"]: lomo.exposure(r, fit, cfg["kits"]) for r in known})


def strata(scores, by_id, fold, cfg):
    _, masks = exposure_groups(fold, by_id, cfg)
    return {name: {str(k): lomo.rank_counts(scores, by_id, k, ARMS[-1], keep) for k in ARMS}
            for name, keep in masks.items()}


def load_scores(path, by_id, fold):
    with np.load(path) as saved:
        ids, lengths, logits = saved["ids"].tolist(), saved["lengths"].tolist(), saved["logits"]
    if set(ids) != set(fold["inner"]) | set(fold["held_out"]) or len(ids) != len(set(ids)):
        raise ValueError("Saved scores do not cover the fold's inner and held-out tracklets")
    if any(n != min(by_id[k]["frames"], ARMS[-1]) for k, n in zip(ids, lengths)) or logits.shape != (sum(lengths), 100):
        raise ValueError("Saved logits do not match the 25-frame budget")
    bounds = np.cumsum([0] + lengths)
    return {k: logits[a:b] for k, a, b in zip(ids, bounds, bounds[1:])}


def summarize(args):
    cfg = json.loads(args.protocol.read_text())
    public = json.loads(lomo.PROVENANCE.read_text())
    rows, crops = lomo.link(args.index, args.tracking, args.manifest)
    lomo.assign_teams(rows)
    if public_hash(rows) != public["roster_sha256"]:
        raise ValueError("Roster differs from the published provenance")
    by_id = {r["id"]: r for r in rows}
    folds = lomo.build_folds(rows, cfg["seed"], cfg["inner_fraction"])
    out = dict(study=cfg["id"], protocol_sha256=public_hash(cfg), roster_sha256=public_hash(rows), epochs=cfg["training"]["epochs"],
               scope="Exposed-release leave-one-match-out refits. Development evidence, not independent validation",
               folds={}, pooled={})
    pooled = {}
    for game in lomo.GAMES:
        summary = json.loads((args.results / f"fold-{game}.json").read_text())
        weights_sha = verify(game, args.run, summary, cfg, out["roster_sha256"], out["protocol_sha256"])
        scores = load_scores(args.run / f"fold-{game}" / "scores.npz", by_id, folds[game])
        held = {k: scores[k] for k in folds[game]["held_out"]}
        final = summary["final"]
        if final["held_out"]["5"] != {k: v for k, v in lomo.rank_counts(held, by_id, 5, ARMS[-1]).items()}:
            raise ValueError("Saved logits do not reproduce the published held-out counts")
        cross = strata(held, by_id, folds[game], cfg)
        for name, arms in cross.items():
            for arm, counts in arms.items():
                add(pooled.setdefault(name, {}).setdefault(arm, {}), counts)
        for arm, counts in final["held_out"].items():
            add(pooled.setdefault("held_out_all", {}).setdefault(arm, {}), counts)
        for name, counts in final["inner"].items():
            add(pooled.setdefault("same_match_holdout", {}).setdefault(name, {}), counts)
        out["folds"][game] = dict(
            weights_epoch15_sha256=weights_sha, tracklets=summary["tracklets"], scored_frames=summary["scored_frames"],
            fitting_pool_frames=summary["fitting_pool_frames"], parameters=summary["parameters"],
            fit_seconds=summary["fit_seconds"], final_scoring_seconds=summary["final_scoring_seconds"],
            peak_gpu_memory_mb=summary["gpu_memory_mb"], environment=summary["environment"],
            epoch_log=[{k: r[k] for k in ("epoch", "loss", "frame_accuracy", "images_per_second",
                                         "inner_five_frame_top1", "held_out_five_frame_top1")} for r in summary["epochs"]],
            epoch15=dict(fit=final["fit"], inner=final["inner"], held_out=final["held_out"],
                         squads={k: v for k, v in final["held_out_strata"].items() if k.startswith("squad_")},
                         exposure=cross))
    folds_out = out["folds"]
    five = {g: rate(f["epoch15"]["held_out"]["5"]) for g, f in folds_out.items()}
    gate = {g: rate(f["epoch15"]["inner"]["5"]) for g, f in folds_out.items()}
    kit_absent = rate(pooled["kit_absent_number_in_fit"]["5"])
    together = rate(pooled["kit_and_number_in_fit_together"]["5"])
    out["pooled"] = pooled
    out["headline"] = dict(
        five_frame_top1_by_match=five, mean_over_matches=float(np.mean(list(five.values()))),
        pooled_five_frame_top1=rate(pooled["held_out_all"]["5"]), adequacy_gate=dict(
            threshold=cfg["evaluation"]["adequate_inner_five_frame_top1"], inner_five_frame_top1=gate,
            adequate={g: v >= cfg["evaluation"]["adequate_inner_five_frame_top1"] for g, v in gate.items()}),
        predictions=dict(
            kit_absent_number_in_fit=dict(top1=kit_absent, counts=pooled["kit_absent_number_in_fit"]["5"],
                                          below_20_percent=kit_absent < .20, at_least_50_percent=kit_absent >= .50),
            kit_and_number_together=dict(top1=together, counts=pooled["kit_and_number_in_fit_together"]["5"],
                                         above_70_percent=together > .70)),
        number_ceiling=dict(absent_from_fit=pooled["number_absent_from_fit"]["5"]["n"], known=pooled["held_out_all"]["5"]["n"]))
    write_new(args.results / "summary.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "tracking", "manifest", "run", "results"):
        p.add_argument(name, type=Path)
    p.add_argument("--protocol", type=Path, default=lomo.PROTOCOL)
    summarize(p.parse_args())
