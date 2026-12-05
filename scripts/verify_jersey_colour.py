"""Verify completed colour checkpoints and read back three models on the same source tracklets."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import jersey_lomo as lomo, train_jersey_lomo as trainer
    from .compare_jersey_heads import paired
    from .summarize_jersey_lomo import ARMS, load_scores
    from .build_jersey_cohort import public_hash, write_new
    from .index_jersey_archive import sha
else:
    import jersey_lomo as lomo
    import train_jersey_lomo as trainer
    from compare_jersey_heads import paired
    from summarize_jersey_lomo import ARMS, load_scores
    from build_jersey_cohort import public_hash, write_new
    from index_jersey_archive import sha

STUDIES = {"whole_number":"jersey-lomo-001", "digits":"jersey-digit-001", "colour":"jersey-colour-001"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoints(folder, fold, model, cfg, initial_batches):
    spec = {k:fold[k] for k in ("study","fold","protocol_sha256","roster_sha256","driver_sha256","folds_sha256","environment")}
    if (trainer.code_hash(trainer.__file__) != spec["driver_sha256"]
            or trainer.code_hash(lomo.__file__) != spec["folds_sha256"] or public_hash(cfg) != spec["protocol_sha256"]):
        raise ValueError("Colour checkpoint source or protocol mismatch")
    state = torch.load(folder/"state.pt", weights_only=True, map_location="cpu")
    epochs = cfg["training"]["epochs"]
    if (state["spec"] != spec or state["log"] != fold["epochs"] or state["scheduler"]["last_epoch"] != epochs
            or [v["epoch"] for v in state["log"]] != list(range(1,epochs+1))):
        raise ValueError("Resume state disagrees with the completed fold")
    paths = sorted(folder.glob("weights-epoch-*.pt"))
    if [p.name for p in paths] != [f"weights-epoch-{i:02d}.pt" for i in range(1,epochs+1)]:
        raise ValueError("Epoch checkpoint inventory differs from registration")
    fingerprints = []
    t = cfg["training"]
    for epoch, path in enumerate(paths, 1):
        weights = torch.load(path, weights_only=True, map_location="cpu")
        model.load_state_dict(weights, strict=True)
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in weights.values()):
            raise ValueError("Nonfinite checkpoint")
        steps = epoch * t["presentations_per_epoch"] // t["batch"]
        if any(weights[k].item() - initial != steps for k,initial in initial_batches.items()):
            raise ValueError("Epoch weights disagree with the registered number of training batches")
        fingerprints.append(sha(path))
    if (len(set(fingerprints)) != epochs or state["model"].keys() != weights.keys()
            or any(not torch.equal(v, state["model"][k]) for k,v in weights.items())):
        raise ValueError("Duplicate weights or final checkpoint and resume state disagree")
    return fingerprints


def verify(args):
    torch.set_num_threads(2)
    root = lomo.ROOT
    cfg = read(root/"experiments/jersey-colour-001/protocol.json")
    if sha(args.init) != cfg["initialization"]["sha256"]:
        raise ValueError("Unexpected ImageNet initialization")
    initial_batches = {k:v.item() for k,v in torch.load(args.init, weights_only=True, map_location="cpu").items()
                       if k.endswith("num_batches_tracked")}
    rows, _ = lomo.link(args.index,args.tracking,args.manifest)
    lomo.assign_teams(rows)
    by_id = {r["id"]:r for r in rows}
    folds = lomo.build_folds(rows,cfg["seed"],cfg["inner_fraction"])
    out = dict(scope="Development games 4, 6 and 9 only", roster_sha256=public_hash(rows),
               colour_protocol_sha256=public_hash(cfg), costs={}, by_match={}, checkpoint_sha256={})
    if out["roster_sha256"] != read(lomo.PROVENANCE)["roster_sha256"]:
        raise ValueError("Source roster mismatch")
    outcomes = {name:[] for name in STUDIES}
    for name, study in STUDIES.items():
        summary = read(root/"results"/study/"summary.json")
        protocol = read(root/"experiments"/study/"protocol.json")
        if (summary["roster_sha256"] != out["roster_sha256"] or summary["protocol_sha256"] != public_hash(protocol)):
            raise ValueError("Wrong fitting roster or protocol")
        m = protocol["model"]
        model = trainer.build_model(None, m["dropout"], cfg["training"]["head_seed"], m.get("head","number"))
        cost = dict(parameters=sum(p.numel() for p in model.parameters()),
                    head_parameters=sum(p.numel() for p in model.classifier.parameters()), folds={})
        for game, split in folds.items():
            folder = args.runs/study/"run"/f"fold-{game}"
            report = read(root/"results"/study/f"fold-{game}.json")
            f = summary["folds"][game]
            if (report["parameters"] != cost["parameters"] or report["protocol_sha256"] != public_hash(protocol)
                    or f["weights_epoch15_sha256"] != sha(folder/"weights-epoch-15.pt")):
                raise ValueError("Model or published final weight mismatch")
            if name == "colour":
                out["checkpoint_sha256"][game] = checkpoints(folder, report, model, cfg, initial_batches)
            scores = load_scores(folder/"scores.npz", by_id, split)
            if any(not np.isfinite(v).all() for v in scores.values()):
                raise ValueError("Nonfinite saved prediction")
            for partition in ("inner","held_out"):
                subset = {k:scores[k] for k in split[partition]}
                for arm in ARMS:
                    if lomo.rank_counts(subset, by_id, arm, 25) != f["epoch15"][partition][str(arm)]:
                        raise ValueError("Saved predictions disagree with the aggregate")
            ids = [k for k in split["held_out"] if by_id[k]["label"] > 0]
            outcomes[name].append(np.array([lomo.track_rank(scores[k],by_id[k],5,25)==1 for k in ids]))
            cost["folds"][game] = dict(fit_seconds=f["fit_seconds"], final_scoring_seconds=f["final_scoring_seconds"],
                presentations=report["presentations"], peak_reserved_mib=f["peak_gpu_memory_mb"]["peak_reserved"])
        cost["fit_seconds"] = sum(f["fit_seconds"] for f in cost["folds"].values())
        cost["presentations"] = sum(f["presentations"] for f in cost["folds"].values())
        cost["fitting_images_per_second"] = cost["presentations"]/cost["fit_seconds"]
        out["costs"][name] = cost
    for i,game in enumerate(folds):
        out["by_match"][game] = {f"{a}_to_{b}":paired(outcomes[a][i],outcomes[b][i],(a,b)) for a,b in combinations(STUDIES,2)}
    out["pooled"] = {f"{a}_to_{b}":paired(np.concatenate(outcomes[a]),np.concatenate(outcomes[b]),(a,b))
                     for a,b in combinations(STUDIES,2)}
    write_new(args.output,out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index","tracking","manifest","runs","init","output"):
        p.add_argument(name,type=Path)
    verify(p.parse_args())
