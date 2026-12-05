"""Score a complete, source-verified private game-8 capture; write only aggregate public results."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
from scipy.special import softmax
from sklearn.metrics import (average_precision_score, log_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

if __package__:
    from . import jersey_game8_rules as rules
    from .build_jersey_cohort import public_hash, write_new
    from .capture_jersey_game8 import MODEL_SHA, SEQUENCES, ZIP_SHA, sha
    from .measure_jersey_budgets import selected_indices
else:
    import jersey_game8_rules as rules
    from build_jersey_cohort import public_hash, write_new
    from capture_jersey_game8 import MODEL_SHA, SEQUENCES, ZIP_SHA, sha
    from measure_jersey_budgets import selected_indices

ARMS = ("one", "five", "full")


def unpack(blob, dtype, shape):
    return np.frombuffer(zlib.decompress(blob), dtype=dtype).reshape(shape)


def quantiles(values):
    if not len(values):
        return None
    return dict(zip(("min", "p10", "p25", "median", "p75", "p90", "max"),
                    np.quantile(values, [0, .10, .25, .50, .75, .90, 1]).tolist()))


def within_quality(values, correct):
    low, high = np.quantile(values, [.25, .75])
    if low >= high:
        return None
    a, b = values <= low, values >= high
    return [int(a.sum()), int(b.sum()), float(correct[a].mean()), float(correct[b].mean())]


def load_tracks(run):
    roster = json.loads((run / "roster.json").read_text())
    db = sqlite3.connect((run / "scores.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        cfg = json.loads(db.execute("SELECT value FROM config WHERE id=1").fetchone()[0])
        inventory = dict(db.execute("SELECT id,n FROM scores"))
        expected_folds = {str(seq): i for i, group in enumerate(np.array_split(SEQUENCES, 5)) for seq in group}
        if (cfg["game"] != "8" or cfg["checkpoint"] != MODEL_SHA or cfg["crop_zip"] != ZIP_SHA["test"]
                or cfg["roster_sha256"] != public_hash(roster) or len(roster) != 396 or len(inventory) != len(roster)
                or inventory != {r["id"]: r["frames"] for r in roster}
                or any(r["game"] != "8" or r["fold"] != expected_folds.get(r["sequence"]) for r in roster)
                or sum(inventory.values()) != 164363 or sum(r["label"] == -1 for r in roster) != 75
                or any(r["label"] != -1 and not 1 <= r["label"] <= 99 for r in roster)):
            raise ValueError("Incomplete or incorrect reserved-match inventory")
        tracks = []
        for r in roster:
            n = r["frames"]
            fb, qb, lb = db.execute("SELECT frames,quality,logits FROM scores WHERE id=?", (r["id"],)).fetchone()
            frame = unpack(fb, "<i4", (n,))
            quality = unpack(qb, "<f4", (n, 4))
            logits = unpack(lb, "<f4", (n, 100))
            if (np.any(np.diff(frame) <= 0) or not np.isfinite(logits).all()
                    or not np.isfinite(quality).all() or np.any(quality[:, :2] <= 0)):
                raise ValueError("Invalid cached frame IDs, measurements or logits")
            p = softmax(logits.astype(np.float64), axis=1)
            tracks.append(summarize_track(r, p, quality))
        return tracks, cfg
    finally:
        db.close()


def summarize_track(record, p, quality):
    row = dict(record)
    y = row["label"]
    per_frame = p.argmax(axis=1)
    correct = per_frame == y
    area = quality[:, 0].astype(float) * quality[:, 1]
    row.update(frame_correct=int(correct.sum()), median_area=float(np.median(area)),
               median_width=float(np.median(quality[:, 0])), median_height=float(np.median(quality[:, 1])),
               median_edge=float(np.median(quality[:, 2])), median_contrast=float(np.median(quality[:, 3])),
               flips=float((per_frame[1:] != per_frame[:-1]).mean()) if len(p)>1 else None,
               distinct=int(len(np.unique(per_frame))), within_area=within_quality(area, correct),
               within_edge=within_quality(quality[:, 2], correct))
    for arm in ARMS:
        indices = selected_indices(len(p), arm)
        observed = p[indices]
        winners = per_frame[indices]
        row[arm] = dict(q=observed.mean(axis=0), vote=rules.plurality(winners),
                        has_true=bool(np.any(winners == y)), n=len(indices))
        if arm == "five":
            _, row["features"], row["weighted_q"] = rules.five_features(observed, quality[indices])
    return row


def top_metrics(q, y):
    order = np.argsort(-q, axis=1, kind="stable")
    rank = (order == y[:, None]).argmax(axis=1) + 1
    counts = {str(k): int((rank <= k).sum()) for k in (1, 3, 5, 10)}
    return dict(n=len(y), top_k_correct=counts, top_k_accuracy={k: v/len(y) for k, v in counts.items()},
                true_rank=quantiles(rank), true_probability=quantiles(q[np.arange(len(y)), y]))


def number_baselines(tracks, y):
    known = y > 0
    output = {}
    for arm in ARMS:
        q = np.stack([r[arm]["q"] for r in tracks])[known]
        vote = np.array([r[arm]["vote"] for r in tracks])[known]
        output[arm] = dict(mean=top_metrics(q, y[known]), plurality_correct=int((vote == y[known]).sum()),
                           plurality_accuracy=float((vote == y[known]).mean()),
                           mean_vs_plurality_changed=int((q.argmax(axis=1) != vote).sum()),
                           any_frame_winner_correct=sum(r[arm]["has_true"] for r in tracks if r["label"] > 0),
                           observations=sum(r[arm]["n"] for r in tracks))
    return output


def bin_reliability(score, target):
    # Score 1 belongs to the last interval; empty bins have no observed success rate.
    membership = np.minimum((score * 10).astype(int), 9)
    bins = []
    ece = 0.
    for i in range(10):
        sel = membership == i
        count = int(sel.sum())
        avg = float(score[sel].mean()) if count else None
        observed = float(target[sel].mean()) if count else None
        if count:
            ece += count * abs(avg - observed) / len(score)
        bins.append(dict(low=i/10, high=(i+1)/10, n=count, confidence=avg, observed=observed))
    return dict(ece=ece, bins=bins)


def number_calibration(q, y):
    confidence, winner = q.max(axis=1), q.argmax(axis=1)
    truth_prob = q[np.arange(len(y)), y]
    brier = np.square(q).sum(axis=1) - 2 * truth_prob + 1
    return dict(n=len(y), nll=float(-np.log(np.maximum(truth_prob, 1e-30)).mean()),
                multiclass_brier=float(brier.mean()), mean_max=float(confidence.mean()),
                **top_label_calibration(confidence, winner == y))


def top_label_calibration(score, correct):
    return dict(top_label_brier=float(np.square(score - correct).mean()),
                top_label_logloss=float(log_loss(correct, np.c_[1-score, score], labels=[False, True])),
                **bin_reliability(score, correct))


def binary_calibration(score, unknown):
    fpr, tpr, _ = roc_curve(unknown, score)
    precision, recall, _ = precision_recall_curve(unknown, score)
    return dict(roc_auc=float(roc_auc_score(unknown, score)),
                average_precision=float(average_precision_score(unknown, score)),
                brier=float(np.square(score - unknown).mean()),
                logloss=float(log_loss(unknown, np.c_[1-score, score], labels=[False, True])),
                roc=dict(fpr=fpr.tolist(), tpr=tpr.tolist()),
                pr=dict(precision=precision.tolist(), recall=recall.tolist()),
                **bin_reliability(score, unknown))


def cross_fit(q, x, weighted_q, y, folds):
    preds = {name: np.full(len(y), -99) for name in rules.RULES}
    q_temp = np.empty_like(q)
    top_platt = np.empty(len(y))
    binary = {"inverse_confidence": 1 - q.max(axis=1), "confidence": np.empty(len(y)), "probe": np.empty(len(y))}
    splits = []
    for fold in range(5):
        val = folds == fold
        train = ~val
        if not val.any() or len(np.unique(y[train] == -1)) != 2:
            raise ValueError("Empty validation fold or single-class fitting data")
        fit = rules.fit_rules(q[train], x[train], y[train])
        q_temp[val] = rules.temperature(q[val], fit["temperature"])
        readable_train = train & (y > 0)
        model = rules.fit_probe(x[readable_train, :1], q[readable_train].argmax(axis=1) == y[readable_train])
        top_platt[val] = rules.probe_score(x[val, :1], model)
        binary["confidence"][val] = rules.probe_score(x[val, :1], fit["confidence"])
        binary["probe"][val] = rules.probe_score(x[val], fit["probe"])
        for name in preds:
            preds[name][val] = rules.decide(name, q[val], x[val], weighted_q[val], fit)
        splits.append(dict(fold=fold, train=int(train.sum()), scored=int(val.sum()),
                           known=int((y[val] > 0).sum()), unreadable=int((y[val] == -1).sum()),
                           temperature=fit["temperature"], thresholds=[fit["low"], fit["high"]],
                           confidence_cut=fit["confidence"]["threshold"], probe_cut=fit["probe"]["threshold"]))
    if any(np.any(pred == -99) for pred in preds.values()):
        raise ValueError("Out-of-fold predictions have incomplete coverage")
    return preds, q_temp, top_platt, binary, splits


def confidence_analysis(q, y):
    conf, winner = q.max(axis=1), q.argmax(axis=1)
    known = y > 0
    results = {}
    bins = np.linspace(0, 1, 21)
    for name, group in (("known_correct", known & (winner == y)), ("known_wrong", known & (winner != y)),
                        ("unreadable", ~known)):
        vals = conf[group]
        p = q[group]
        results[name] = dict(n=len(vals), quantiles=quantiles(vals), mean=float(vals.mean()) if len(vals) else None,
                             entropy_nats=quantiles(-(p*np.log(np.maximum(p,1e-30))).sum(axis=1)),
                             winner_margin=quantiles(vals - np.sort(p, axis=1)[:, -2]),
                             top_five_mass=quantiles(np.sort(p, axis=1)[:, -5:].sum(axis=1)),
                             index_zero_mass=quantiles(p[:, 0]),
                             below_035=int((vals < .35).sum()),
                             between_035_060=int(((vals >= .35) & (vals < .60)).sum()),
                             at_least_060=int((vals >= .60).sum()), histogram=np.histogram(vals, bins)[0].tolist())
    return dict(groups=results, histogram_edges=bins.tolist(), index_zero_winners=int((winner == 0).sum()))


def selective_curve(q, y):
    conf, win = q.max(axis=1), q.argmax(axis=1)
    points = []
    for t in np.linspace(1., 0., 101):
        issued = (conf >= t) & (win > 0)
        if issued.any():
            points.append([float(t), float(issued.mean()), float((win[issued] == y[issued]).mean())])
    return points


def confusion(q, y):
    win = q.argmax(axis=1)
    support = Counter(map(int, y))
    wrong = Counter((int(a), int(b)) for a, b in zip(y, win) if a != b)
    pairs = [dict(truth=a, winner=b, count=n, truth_support=support[a]) for (a,b),n in wrong.most_common()]
    return dict(directed_errors=pairs, most_frequent_winners=Counter(map(str, win)).most_common(10),
                distinct_truth=len(support), distinct_winners=int(len(np.unique(win))),
                by_number=[dict(label=k, n=n, correct=int(((y == k) & (win == k)).sum()))
                           for k,n in sorted(support.items())])


def paired(reference, challenger, y):
    a, b = reference == y, challenger == y
    return dict(gains=int((~a & b).sum()), losses=int((a & ~b).sum()),
                both_correct=int((a & b).sum()), both_wrong=int((~a & ~b).sum()))


def quality_analysis(tracks, known_winner, weighted):
    known = [r for r in tracks if r["label"] > 0]
    y = np.array([r["label"] for r in known])
    results = dict(measurements={}, within_track={})
    signals = {"width": "median_width", "height": "median_height", "native_pixel_area": "median_area",
               "edge_energy": "median_edge", "intensity_sd": "median_contrast"}
    for name, key in signals.items():
        values = np.array([r[key] for r in known])
        boundaries = np.quantile(values, [1/3, 2/3])
        group = np.searchsorted(boundaries, values, side="right")
        results["measurements"][name] = dict(cutoffs=boundaries.tolist(), quantiles=quantiles(values),
            strata=[dict(n=int((group == i).sum()), correct=int((known_winner[group == i] == y[group == i]).sum()))
                    for i in range(3)])
    for key in ("area", "edge"):
        values = np.array([r["within_"+key] for r in known if r["within_"+key] is not None])
        results["within_track"][key] = dict(tracks=len(values), low_frames=int(values[:, 0].sum()),
            high_frames=int(values[:, 1].sum()), mean_low=float(values[:, 2].mean()), mean_high=float(values[:, 3].mean()),
            mean_paired_difference=float((values[:, 3]-values[:, 2]).mean()))
    results["quality_weighted"] = dict(**top_metrics(weighted, y),
                                      paired_vs_uniform=paired(known_winner, weighted.argmax(axis=1), y))
    results["temporal"] = {}
    all_y = np.array([r["label"] for r in tracks])
    five = np.array([r["five"]["q"].argmax() for r in tracks])
    for name, mask in (("known_correct", (all_y > 0) & (all_y == five)),
                       ("known_wrong", (all_y > 0) & (all_y != five)), ("unreadable", all_y == -1)):
        subset = [r for r, keep in zip(tracks, mask) if keep]
        results["temporal"][name] = dict(n=len(subset), five_winner_agreement=quantiles([r["features"][3] for r in subset]),
            adjacent_full_flip=quantiles([r["flips"] for r in subset if r["flips"] is not None]),
            distinct_full_winners=quantiles([r["distinct"] for r in subset]))
    results["all_known_frames"] = dict(n=sum(r["frames"] for r in known), matching_track_label=sum(r["frame_correct"] for r in known))
    return results


def analyze(run, out):
    tracks, cfg = load_tracks(run)
    y = np.array([r["label"] for r in tracks])
    folds = np.array([r["fold"] for r in tracks])
    q = np.stack([r["five"]["q"] for r in tracks])
    x = np.stack([r["features"] for r in tracks])
    weighted = np.stack([r["weighted_q"] for r in tracks])
    winner = q.argmax(axis=1)
    known = y > 0
    preds, adjusted, top_platt, binary, splits = cross_fit(q, x, weighted, y, folds)
    scores = {name: rules.metrics(y, pred) for name, pred in preds.items()}
    chosen = min(rules.RULES, key=lambda name: rules.preference(scores[name]))
    fit = rules.fit_rules(q, x, y)
    frozen = dict(rule=chosen, fit=fit, features=list(rules.FEATURES), checkpoint=MODEL_SHA,
                  input="five rank-uniform temporal observations; FP32 model; 100 unmasked probabilities",
                  training="SoccerNet game 8 only", numeric_labels=[1,99], unreadable=-1, abstention=None,
                  rules_source_sha256=hashlib.sha256(Path(rules.__file__).read_text(encoding="utf-8").encode()).hexdigest(),
                  development_roster_sha256=cfg["roster_sha256"])
    curves = dict(numeric_only=selective_curve(q, y), numeric_curve_columns=["threshold","coverage_all","accuracy_issued"],
                  number_reliability={k:number_calibration(v[known], y[known]) for k,v in (("raw",q),("temperature",adjusted))},
                  readability={k:binary_calibration(v, ~known) for k,v in binary.items()})
    curves["number_reliability"]["top_label_logistic"] = top_label_calibration(top_platt[known], winner[known] == y[known])
    hist = preds["historical"]
    disposition = {}
    for label, mask in (("known", known), ("unreadable", ~known)):
        disposition[label] = dict(n=int(mask.sum()), unreadable=int(((hist == -1) & mask).sum()),
                                  abstain=int(((hist == -2) & mask).sum()), numeric=int(((hist > 0) & mask).sum()),
                                  correct_numeric=int(((hist > 0) & (hist == y) & mask).sum()))
    out_data = dict(game="8", tracks=len(y), known=int(known.sum()), unreadable=int((~known).sum()),
                    frames=sum(r["frames"] for r in tracks), sequences=len(SEQUENCES), capture=cfg,
                    cache_sha256=sha(run/"scores.sqlite"), folds=splits, baselines=number_baselines(tracks, y),
                    confidence=confidence_analysis(q, y), historical_disposition=disposition,
                    number_confusions=confusion(q[known], y[known]),
                    quality=quality_analysis(tracks, winner[known], weighted[known]), candidate_oof=scores,
                    paired_vs_historical={name:paired(hist, pred, y) for name,pred in preds.items()},
                    frozen_challenger=chosen, optimistic_same_winner_correct=int((winner[known] == y[known]).sum()+(~known).sum()))
    out.mkdir(parents=True, exist_ok=True)
    write_new(out/"diagnostics.json", out_data)
    write_new(out/"curves.json", curves)
    write_new(out/"frozen-rule.json", frozen)
    with (out/"thresholds.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for low, high, m in rules.threshold_grid(q, y):
            row = dict(unreadable_below=low, number_at_least=high, **m)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    write_new(run/"track-diagnostics.json", {r["id"]:dict(winner=int(w)) for r,w in zip(tracks,winner)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_run", type=Path)
    parser.add_argument("public_results", type=Path)
    args = parser.parse_args()
    analyze(args.private_run, args.public_results)
