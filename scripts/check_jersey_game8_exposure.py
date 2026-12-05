"""Supplementary readback: relate game-8 number results to the classifier's historical fitting labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

if __package__:
    from .build_jersey_cohort import write_new
    from .index_jersey_archive import ZIP_SHA, sha
    from .replay_jersey import split_ids
else:
    from build_jersey_cohort import write_new
    from index_jersey_archive import ZIP_SHA, sha
    from replay_jersey import split_ids


def fitting_support(train):
    held_out = set(split_ids(train))
    return Counter(label for key, label in train.items() if key not in held_out and label != -1)


def exposure(support, confusions):
    truth = {row["label"]: row for row in confusions["by_number"]}
    wins = Counter({label: row["correct"] for label, row in truth.items() if row["correct"]})
    for row in confusions["directed_errors"]:
        wins[row["winner"]] += row["count"]
    if sum(wins.values()) != sum(row["n"] for row in truth.values()):
        raise ValueError("Winner counts do not cover the known tracks")
    groups = {name: Counter(numbers=0, tracks=0, five_correct=0) for name in ("seen_number", "unseen_number")}
    for label, row in truth.items():
        groups["seen_number" if support[label] else "unseen_number"].update(
            numbers=1, tracks=row["n"], five_correct=row["correct"])
    return dict(distinct_numbers_in_fitting_tracks=len(support), known_tracks_by_number_exposure=groups,
                winners_on_known_tracks=dict(seen_number=sum(n for k, n in wins.items() if support[k]),
                                             unseen_number=sum(n for k, n in wins.items() if not support[k])),
                by_number=[dict(label=k, fitting_tracks=support[k], game8_tracks=truth[k]["n"] if k in truth else 0,
                                five_correct=truth[k]["correct"] if k in truth else 0, five_wins=wins[k])
                           for k in sorted(set(truth) | set(wins))])


def readback(train_index, diagnostics):
    con = sqlite3.connect(train_index.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key,value FROM meta"))
        train = dict(con.execute("SELECT id,label FROM tracks"))
        if meta["zip"] != ZIP_SHA["train"] or int(meta["complete"]) != len(train):
            raise ValueError("Invalid historical exposure index")
    finally:
        con.close()
    data = json.loads(diagnostics.read_text())
    return dict(scope="Supplementary descriptive label coverage added after the registered design",
                diagnostics_sha256=sha(diagnostics), observations="five rank-uniform frames, mean probability",
                **exposure(fitting_support(train), data["number_confusions"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("train_index", "diagnostics", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    write_new(args.output, readback(args.train_index, args.diagnostics))
