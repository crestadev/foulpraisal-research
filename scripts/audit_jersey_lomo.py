"""Publish aggregate match, squad and fold provenance for the exposed jersey release."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from . import jersey_lomo as lomo
    from .build_jersey_cohort import TRACKING_REV, ini, public_hash, write_new
    from .index_jersey_archive import JERSEY_REVISION, ZIP_SHA, sha
else:
    import jersey_lomo as lomo
    from build_jersey_cohort import TRACKING_REV, ini, public_hash, write_new
    from index_jersey_archive import JERSEY_REVISION, ZIP_SHA, sha


def game8_rows(run, tracking, manifest, diagnostics):
    """Development-match tracks with their annotated side and the saved five-frame winner. No new inference."""
    roster = json.loads((run/"roster.json").read_text())
    winners = json.loads((run/"track-diagnostics.json").read_text())
    digests = json.loads(manifest.read_text())
    if public_hash(roster) != diagnostics["capture"]["roster_sha256"] or set(winners) != {r["id"] for r in roster}:
        raise ValueError("Development roster or saved winners differ from the published diagnosis")
    rows = []
    for seq in sorted({r["sequence"] for r in roster}):
        path = tracking/seq/"gameinfo.ini"
        info = ini(path)
        if info["gameID"] != "8" or sha(path) != digests[f"test/{seq}/gameinfo.ini"]:
            raise ValueError("Source outside the development match")
        notes = lomo.clip_notes(info)
        rows += [dict(r, **notes[r["source_track"]], winner=winners[r["id"]]["winner"])
                 for r in roster if r["sequence"] == seq]
    return rows


def game8_readback(rows, exposed, kits):
    """Saved five-frame top-1 of the frozen classifier by squad and by what the exposed release contains."""
    fit = [r for r in exposed if lomo.stratum(r) == "known"]
    out = defaultdict(Counter)
    for r in rows:
        if r["label"] != -1:
            seen = lomo.exposure(r, fit, kits)
            group = ("kit_and_number_seen_together" if seen["kit_number_in_fit"]
                     else "kit_seen_number_new_to_kit" if seen["kit_in_fit"]
                     else "kit_new_number_seen_elsewhere" if seen["number_in_fit"] else "kit_new_number_new")
            correct = int(r["winner"] == r["label"])
            out[lomo.squad(r)].update({"known": 1, "top1": correct, group: 1, group+"_top1": correct})
    return {name: dict(kit=kits[name], **counts) for name, counts in sorted(out.items())}


def audit(args):
    cfg = json.loads(lomo.PROTOCOL.read_text())
    diagnostics = json.loads(args.game8_diagnostics.read_text())
    rows, crops = lomo.link(args.train_index, args.tracking_train, args.manifest)
    development = game8_rows(args.game8_run, args.tracking_test, args.manifest, diagnostics)
    lomo.assign_teams(rows)
    lomo.assign_teams(development)
    squads = lomo.team_overlap(rows + development)
    for name, number in cfg["squad_anchor_numbers"].items():
        rival = name[:-1] + ("b" if name[-1] == "a" else "a")
        if number not in squads["squads"][name] or number in squads["squads"][rival]:
            raise ValueError("Squad names differ from the registered anchors")
    readback = game8_readback(development, rows, cfg["kits"])
    if (sum(v["known"] for v in readback.values()) != diagnostics["known"]
            or sum(v["top1"] for v in readback.values()) != diagnostics["baselines"]["five"]["mean"]["top_k_correct"]["1"]):
        raise ValueError("Squad readback does not reproduce the published game 8 totals")
    out = dict(study=cfg["id"], jersey_revision=JERSEY_REVISION, archive_sha256=ZIP_SHA["train"],
               tracking_revision=TRACKING_REV, protocol_sha256=public_hash(cfg), roster_sha256=public_hash(rows),
               kits=cfg["kits"], kit_evidence=cfg["kit_evidence"], squads=squads,
               game8_frozen_classifier_by_squad=dict(
                   scope="Post hoc readback of the completed development diagnosis; no new inference",
                   diagnostics_sha256=sha(args.game8_diagnostics), squads=readback),
               **lomo.describe(rows, crops, cfg["seed"], cfg["inner_fraction"], cfg["kits"],
                               cfg["training"]["frames_per_tracklet"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train_index", "tracking_train", "manifest", "game8_run", "tracking_test", "game8_diagnostics", "output"):
        p.add_argument(name, type=Path)
    audit(p.parse_args())
