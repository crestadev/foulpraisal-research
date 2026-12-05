"""Leave-one-match-out folds on the exposed jersey release: source linkage, leakage checks and fixed frame budgets."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

if __package__:
    from .build_jersey_cohort import PROTOCOL as PRIOR, hashes, ini, order, public_hash, resolve, source_tracks
    from .index_jersey_archive import ZIP_SHA
    from .replay_jersey import split_ids
else:
    from build_jersey_cohort import PROTOCOL as PRIOR, hashes, ini, order, public_hash, resolve, source_tracks
    from index_jersey_archive import ZIP_SHA
    from replay_jersey import split_ids

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/jersey-lomo-001/protocol.json"
PROVENANCE = ROOT / "results/jersey-lomo-001/provenance.json"
GAMES = ("4", "6", "9")
ROLES = {"player", "goalkeeper", "goalkeepers"}
PARTITIONS = ("fit", "inner", "held_out")


def clip_notes(info):
    """Role, pitch side and number token of each annotated source track in one gameinfo.ini."""
    notes = {}
    for key, value in info.items():
        if key.startswith("trackletid_"):
            description, token = (part.strip() for part in value.split(";"))
            words = description.lower().split()
            notes[int(key.rsplit("_", 1)[1])] = dict(
                role=words[0], side=words[-1] if words[-1] in ("left", "right") else None, token=token)
    return notes


def link(train_index, tracking, manifest):
    """One row per official training folder with its source match, clip window and tracking annotation."""
    lock = json.loads((PRIOR.parent/"cohort.json").read_text())
    digests = json.loads(manifest.read_text())
    sources, observed, _ = source_tracks(tracking, "train")
    if (public_hash(digests) != lock["tracking_metadata_sha256"]
            or observed != {k: v for k, v in digests.items() if k.startswith("train/")}):
        raise ValueError("Unverified training source metadata")
    lookup = defaultdict(list)
    for s in sources:
        for sig in s["signatures"]:
            lookup[sig].append(s)
    clips = {}
    for seq in {s["sequence"] for s in sources}:
        info = ini(tracking/seq/"gameinfo.ini")
        clips[seq] = dict(half=info["gameTimeStart"].split(" - ")[0], start=int(info["clipStart"]),
                          stop=int(info["clipStop"]), notes=clip_notes(info))
    con = sqlite3.connect(train_index.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key,value FROM meta"))
        found = con.execute("SELECT id,label,frames,geometry,crop_hashes FROM tracks").fetchall()
    finally:
        con.close()
    if meta.get("zip") != ZIP_SHA["train"] or int(meta.get("complete", -1)) != len(found):
        raise ValueError("Incomplete or incorrect training index")
    validation = set(split_ids({key: label for key, label, *_ in found}))
    rows, crops, linked = [], {}, set()
    for key, label, n, sig, blob in sorted(found, key=lambda r: int(r[0])):
        s = resolve(sig, "train", lookup)
        identity = (s["sequence"], s["source_track"])
        if identity in linked or len(blob) != 32*n or s["game"] not in GAMES:
            raise ValueError("Non-bijective link, incomplete crop hashes or unexpected match")
        linked.add(identity)
        clip = clips[s["sequence"]]
        rows.append(dict(id=key, game=s["game"], sequence=s["sequence"], source_track=s["source_track"],
                         **clip["notes"][s["source_track"]],
                         half=clip["half"], start=clip["start"], stop=clip["stop"], label=label, frames=n,
                         historical="excluded" if label == -1 else ("validation" if key in validation else "fit")))
        crops[key] = blob
    if len(linked) != len(sources):
        raise ValueError("Tracking sources and jersey folders do not cover the same tracks")
    return rows, crops


def stratum(row):
    """Players and goalkeepers only. The release also labels every ball track as number 1."""
    if row["role"] not in ROLES:
        return None
    return "unreadable" if row["label"] == -1 else "known"


def assign_teams(rows):
    """Name each clip's left and right squads a or b within a match by agreement of their number sets.

    The side token is a pitch side, so it changes between clips. Clips without a known number stay unassigned.
    """
    for game in sorted({r["game"] for r in rows}):
        clips = defaultdict(lambda: dict(left=set(), right=set()))
        for r in rows:
            if r["game"] == game and stratum(r) == "known" and r["side"]:
                clips[r["sequence"]][r["side"]].add(r["label"])
        flipped = {}
        ordered = sorted(clips, key=lambda s: (-len(clips[s]["left"]) - len(clips[s]["right"]), s))
        for _ in range(3):
            for seq in ordered:
                squads = dict(a=Counter(), b=Counter())
                for other, flip in flipped.items():
                    if other != seq:
                        squads["b" if flip else "a"].update(clips[other]["left"])
                        squads["a" if flip else "b"].update(clips[other]["right"])
                keep = sum(squads["a"][n] for n in clips[seq]["left"]) + sum(squads["b"][n] for n in clips[seq]["right"])
                swap = sum(squads["b"][n] for n in clips[seq]["left"]) + sum(squads["a"][n] for n in clips[seq]["right"])
                flipped[seq] = swap > keep
        for r in rows:
            if r["game"] == game:
                known = stratum(r) and r["side"] and r["sequence"] in flipped
                r["team"] = ("a" if (r["side"] == "left") != flipped[r["sequence"]] else "b") if known else None
    return rows


def team_overlap(rows):
    """Number sets of each squad and their overlap within and across matches."""
    squads = defaultdict(set)
    for r in rows:
        if stratum(r) == "known" and r.get("team"):
            squads[r["game"], r["team"]].add(r["label"])
    keys = sorted(squads, key=lambda k: (int(k[0]), k[1]))
    pairs = [dict(first=f"{a[0]}{a[1]}", second=f"{b[0]}{b[1]}", same_match=a[0] == b[0],
                  shared=sorted(squads[a] & squads[b]), jaccard=len(squads[a] & squads[b])/len(squads[a] | squads[b]))
             for i, a in enumerate(keys) for b in keys[i+1:]]
    return dict(squads={f"{g}{t}": sorted(squads[g, t]) for g, t in keys},
                pairs=sorted(pairs, key=lambda p: -p["jaccard"]))


def build_folds(rows, seed, inner_fraction):
    """Per held-out match: fitting tracks, a same-match tracklet holdout and every eligible held-out track."""
    inner = set()
    for game in GAMES:
        known = sorted((r for r in rows if r["game"] == game and stratum(r) == "known"),
                       key=lambda r: order(seed, "inner", game, r["sequence"], r["source_track"]))
        inner.update(r["id"] for r in known[:int(len(known)*inner_fraction)])
    folds = {}
    for game in GAMES:
        exposed = [r for r in rows if r["game"] != game and stratum(r) == "known"]
        folds[game] = dict(fit=[r["id"] for r in exposed if r["id"] not in inner],
                           inner=[r["id"] for r in exposed if r["id"] in inner],
                           held_out=[r["id"] for r in rows if r["game"] == game and stratum(r)])
    return folds


def check_fold(game, fold, rows, crops):
    """Refuse any shared match, clip, tracklet or crop bytes between fitting data and the held-out match."""
    by_id = {r["id"]: r for r in rows}
    groups = {name: [by_id[k] for k in fold[name]] for name in PARTITIONS}
    ids = [k for name in PARTITIONS for k in fold[name]]
    if len(ids) != len(set(ids)) or not all(groups.values()):
        raise ValueError("Empty partition or a tracklet in two partitions")
    exposed = groups["fit"] + groups["inner"]
    if any(r["game"] == game for r in exposed) or any(r["game"] != game for r in groups["held_out"]):
        raise ValueError("Held-out match appears in fitting data")
    if {r["sequence"] for r in exposed} & {r["sequence"] for r in groups["held_out"]}:
        raise ValueError("A source clip crosses the match split")
    if any(stratum(r) != "known" for r in exposed) or any(stratum(r) is None for r in groups["held_out"]):
        raise ValueError("Ineligible role or unreadable label in fitting data")
    seen = {name: {h for k in fold[name] for h in hashes(crops[k])} for name in PARTITIONS}
    if seen["fit"] & seen["inner"] or (seen["fit"] | seen["inner"]) & seen["held_out"]:
        raise ValueError("Identical crop bytes cross a partition")


def uniform_indices(n, k):
    """Rank-uniform positions in time. Budgets 1 and 5 are nested in 25."""
    if n < 1 or k < 1:
        raise ValueError("Empty tracklet or invalid frame budget")
    if k == 1:
        return [(n-1)//2]
    return list(range(n)) if n <= k else [i*(n-1)//(k-1) for i in range(k)]


def epoch_seed(seed, fold, epoch):
    return int(order(seed, "epoch", fold, epoch)[:16], 16)


def balanced_draw(labels, size, rng):
    """Inverse class-frequency sampling with replacement, as in the historical recipe."""
    labels = np.asarray(labels)
    counts = Counter(labels.tolist())
    weights = np.array([1/counts[y] for y in labels.tolist()])
    return rng.choice(len(labels), size=size, replace=True, p=weights/weights.sum())


def quantiles(values):
    return dict(zip(("min", "p25", "median", "p75", "max"), np.quantile(values, [0, .25, .5, .75, 1]).tolist()))


def squad(row):
    return f"{row['game']}{row['team']}" if row.get("team") else None


def exposure(row, fit, kits):
    """Whether a held-out track's number, kit and kit-number pair occur among the fitting tracks."""
    seen = {(kits[squad(f)], f["label"]) for f in fit}
    kit = kits[squad(row)]
    return dict(number_in_fit=row["label"] in {n for _, n in seen}, kit_in_fit=kit in {k for k, _ in seen},
                kit_number_in_fit=(kit, row["label"]) in seen)


def track_rank(logits, row, arm, stored):
    """Rank of the labeled number under mean probability over an arm nested in the stored frames."""
    positions = uniform_indices(row["frames"], stored)
    chosen = np.asarray(logits, dtype=np.float64)[[positions.index(i) for i in uniform_indices(row["frames"], arm)]]
    p = np.exp(chosen - chosen.max(axis=1, keepdims=True))
    q = (p/p.sum(axis=1, keepdims=True)).mean(axis=0)
    return 1 + int((q > q[row["label"]]).sum())


IDENTITY = ("id", "parent_protocol_sha256", "comparator_protocol_sha256", "note", "registered_criteria", "augmentation")


def derived_from_parent(cfg, parent):
    """A protocol that differs from its registered root only in identity fields, the output head and the colour augmentation."""
    def core(c):
        c = {k: v for k, v in c.items() if k not in IDENTITY}
        c["model"] = {k: v for k, v in c["model"].items() if k != "head"}
        return c
    return cfg.get("parent_protocol_sha256") == public_hash(parent) and core(cfg) == core(parent)


def same_except_identity(cfg, other):
    """Equality of two protocols apart from identity fields, the head included."""
    return {k: v for k, v in cfg.items() if k not in IDENTITY} == {k: v for k, v in other.items() if k not in IDENTITY}


def rank_counts(scores, by_id, arm, stored, keep=lambda row: True):
    """Top-k counts of the labeled number under mean probability over an arm nested in the stored frames."""
    counts = Counter(n=0, top1=0, top3=0, top5=0, top10=0)
    for key, logits in scores.items():
        row = by_id[key]
        if row["label"] == -1 or not keep(row):
            continue
        rank = track_rank(logits, row, arm, stored)
        counts.update(n=1, **{f"top{k}": int(rank <= k) for k in (1, 3, 5, 10)})
    return dict(counts)


def describe(rows, crops, seed, inner_fraction, kits, pool, budgets=(5, 25, 50, 100, 200)):
    """Aggregate provenance of the exposed release and of each leave-one-match-out fold. Rows carry squads."""
    games, digests = {}, {}
    for game in GAMES:
        sub = [r for r in rows if r["game"] == game]
        digests[game] = {h for r in sub for h in hashes(crops[r["id"]])}
        windows = sorted({(r["half"], r["start"], r["stop"], r["sequence"]) for r in sub})
        known = [r for r in sub if stratum(r) == "known"]
        unreadable = [r for r in sub if stratum(r) == "unreadable"]
        people = Counter((r["team"], r["label"]) for r in known)
        clips = defaultdict(set)
        for r in known:
            clips[r["team"], r["label"]].add(r["sequence"])
        roles = defaultdict(Counter)
        for r in sub:
            roles[r["role"]]["unreadable" if r["label"] == -1 else "known"] += 1
        games[game] = dict(
            sequences=len(windows), first_sequence=min(w[3] for w in windows),
            last_sequence=max(w[3] for w in windows), sequences_by_half=dict(Counter(w[0] for w in windows)),
            overlapping_clip_windows=sum(a[0] == b[0] and max(a[1], b[1]) < min(a[2], b[2])
                                         for i, a in enumerate(windows) for b in windows[i+1:]),
            folders=len(sub), crops=sum(r["frames"] for r in sub), folders_by_role_and_label=roles,
            eligible_known=len(known), eligible_unreadable=len(unreadable),
            eligible_known_crops=sum(r["frames"] for r in known),
            eligible_unreadable_crops=sum(r["frames"] for r in unreadable),
            known_frames_per_tracklet=quantiles([r["frames"] for r in known]),
            known_tracklets_by_number=dict(sorted(Counter(r["label"] for r in known).items())),
            squad_number_pairs=len(people), tracklets_per_squad_number=quantiles(list(people.values())),
            clips_per_squad_number=quantiles([len(v) for v in clips.values()]),
            squad_number_pairs_in_one_clip=sum(len(v) == 1 for v in clips.values()),
            clips_with_swapped_sides=len({r["sequence"] for r in known if (r["side"] == "left") != (r["team"] == "a")}),
            tracklets_in_minority_squad_for_number=sum(
                n for (team, label), n in people.items() if 5*n <= people["b" if team == "a" else "a", label]),
            eligible_without_squad=sum(stratum(r) is not None and not r["team"] for r in sub))
    eligible = [r for r in rows if stratum(r)]
    other = [r for r in rows if stratum(r) is None and r["label"] != -1]
    historical = {name: dict(by_game=Counter(), by_role=Counter(), frames_per_epoch_at_cap_200=0)
                  for name in ("fit", "validation")}
    for r in rows:
        if r["historical"] != "excluded":
            split = historical[r["historical"]]
            split["by_game"][r["game"]] += 1
            split["by_role"]["player_or_goalkeeper" if stratum(r) else r["role"]] += 1
            split["frames_per_epoch_at_cap_200"] += min(r["frames"], 200)
    folds = build_folds(rows, seed, inner_fraction)
    by_id = {r["id"]: r for r in rows}
    fold_rows = {}
    for game, fold in folds.items():
        check_fold(game, fold, rows, crops)
        fit, inner, held = ([by_id[k] for k in fold[name]] for name in PARTITIONS)
        fit_numbers = {r["label"] for r in fit}
        unseen = [r for r in held if r["label"] != -1 and r["label"] not in fit_numbers]
        squads = defaultdict(Counter)
        for r in held:
            if r["label"] == -1:
                squads[squad(r)]["unreadable"] += 1
            else:
                squads[squad(r)].update(known=1, **{k: int(v) for k, v in exposure(r, fit, kits).items()})
        fold_rows[game] = dict(
            held_out_squads={name: dict(kit=kits[name], **counts) for name, counts in sorted(squads.items())},
            fit_games=[g for g in GAMES if g != game], fit_tracklets=len(fit), inner_tracklets=len(inner),
            fit_numbers=len(fit_numbers), fit_crops=sum(r["frames"] for r in fit),
            fit_frames=sum(min(r["frames"], pool) for r in fit),
            fit_frames_at_budget={str(k): sum(min(r["frames"], k) for r in fit) for k in budgets},
            held_out_known=sum(r["label"] != -1 for r in held), held_out_unreadable=sum(r["label"] == -1 for r in held),
            held_out_crops=sum(r["frames"] for r in held), held_out_numbers=len({r["label"] for r in held} - {-1}),
            held_out_numbers_absent_from_fit=sorted({r["label"] for r in unseen}),
            held_out_known_with_absent_number=len(unseen))
    pairs = [(a, b) for i, a in enumerate(GAMES) for b in GAMES[i+1:]]
    numbers = {g: set(games[g]["known_tracklets_by_number"]) for g in GAMES}
    return dict(
        games=games, folds=fold_rows, folders=len(rows), crops=sum(r["frames"] for r in rows),
        eligible=dict(known=sum(r["label"] != -1 for r in eligible), unreadable=sum(r["label"] == -1 for r in eligible)),
        eligible_label_versus_tracking_number=dict(Counter(
            "unreadable_without_number" if r["label"] == -1 and not r["token"].isdigit()
            else "unreadable_with_number" if r["label"] == -1
            else "known_matching" if r["token"].isdigit() and int(r["token"]) == r["label"] else "known_differing"
            for r in eligible)),
        ineligible_known_labels={role: dict(sorted(Counter(r["label"] for r in other if r["role"] == role).items()))
                                 for role in sorted({r["role"] for r in other})},
        ineligible_known_frames_per_tracklet=quantiles([r["frames"] for r in other]),
        historical_split=historical,
        shared_crop_digests={f"{a}/{b}": len(digests[a] & digests[b]) for a, b in pairs},
        shared_numbers={f"{a}/{b}": len(numbers[a] & numbers[b]) for a, b in pairs},
        numbers_in_all_games=len(set.intersection(*numbers.values())),
        distinct_numbers=len(set.union(*numbers.values())))
