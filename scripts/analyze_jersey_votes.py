"""Verify full replay coverage and analyze saved frame decisions without inference."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

if __package__:
    from .replay_jersey import FRAME_FIELDS, ZIP_HASH, budget_frames, sha, split_ids
else:
    from replay_jersey import FRAME_FIELDS, ZIP_HASH, budget_frames, sha, split_ids


def class_report(pairs):
    truth = Counter(label for label, _ in pairs)
    predicted = Counter(pred for _, pred in pairs)
    correct = Counter(label for label, pred in pairs if label == pred)
    report = []
    for label in sorted(truth.keys() | predicted.keys()):
        tp, n, p = correct[label], truth[label], predicted[label]
        report.append(dict(number=label, support=n, predicted=p, correct=tp,
                           precision=tp/p if p else None, recall=tp/n if n else None, f1=2*tp/(n+p)))
    return dict(classes=report, macro_f1=sum(r["f1"] for r in report)/len(report),
                macro_classes="union of observed reference and predicted numbers")


def reliability(observations):
    bins = [dict(count=0, correct=0, sum_confidence=0.) for _ in range(10)]
    for conf, correct in observations:
        item = bins[min(9, int(conf*10))]
        item["count"] += 1
        item["correct"] += int(correct)
        item["sum_confidence"] += conf
    total = sum(item["count"] for item in bins)
    return dict(bins=bins, equal_width_bins=10,
                ece=sum(abs(item["correct"]-item["sum_confidence"]) for item in bins)/total)


def stable_from(chronological):
    """First 1-based prefix after which the unthresholded plurality never changes."""
    votes = Counter()
    winner, last_change = None, 0
    for i, prediction in enumerate(chronological, 1):
        votes[prediction] += 1
        new_winner = votes.most_common(1)[0][0]
        if new_winner != winner:
            winner, last_change = new_winner, i
    return winner, last_change


def analyze(zip_path, run, historical=None):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    frames = run / "frames.csv"
    if sha(zip_path) != ZIP_HASH or sha(frames) != summary["private_frame_csv_sha256"]:
        raise ValueError("Dataset or saved replay predictions differ from the pinned digests")
    with ZipFile(zip_path) as archive:
        gt = json.loads(archive.read("train/train_gt.json"))
        val = split_ids(gt)
        members = defaultdict(list)
        eligible = set(val)
        for name in archive.namelist():
            part = name.split("/")
            if len(part) == 4 and part[:2] == ["train", "images"] and part[2] in eligible and name.endswith(".jpg"):
                members[part[2]].append(name)
    expected = {name for names in members.values() for name in names}
    scores = {}
    with frames.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != list(FRAME_FIELDS):
            raise ValueError("Unexpected frame CSV header")
        for row in rows:
            name = row["archive_member"]
            if name not in expected or name in scores or int(row["label"]) != gt[name.split("/")[2]]:
                raise ValueError("Unexpected, mislabeled or repeated crop")
            prediction, conf = int(row["argmax"]), float(row["max_softmax"])
            if not 0 <= prediction < 100 or not math.isfinite(conf) or not 0 <= conf <= 1:
                raise ValueError("Invalid classifier output")
            scores[name] = prediction, conf
    if (scores.keys() != expected or set(members) != eligible or len(scores) != summary["unique_evaluated_frames"]
            or sum(map(len, members.values())) != len(scores)):
        raise ValueError("Incomplete or duplicated archive/replay coverage")
    frame_pairs = [(gt[name.split("/")[2]], pred) for name, (pred, _) in scores.items()]
    track_pairs, track_conf, stable, errors = [], [], [], {}
    five_full = Counter()
    for pid in val:
        names = sorted(members[pid])
        counts = Counter(scores[name][0] for name in names)
        pred, n = counts.most_common(1)[0]
        label = gt[pid]
        track_pairs.append((label, pred))
        track_conf.append((n/len(names), pred == label))
        if pred != label:
            errors[pid] = (label, pred, len(names))
        five = Counter(scores[name][0] for name in budget_frames(names, 5)).most_common(1)[0][0]
        five_full[(five == label, pred == label)] += 1
        chronological = budget_frames(names, len(names))
        end_winner, last_change = stable_from(scores[name][0] for name in chronological)
        stable.append((last_change, end_winner == label, end_winner == pred))
    by_policy = {}
    for row in summary["results"]:
        key = (row["budget"], row["threshold"])
        if key in by_policy:
            raise ValueError("Repeated policy row")
        by_policy[key] = row
    full = by_policy["full", 0.]
    if (full["correct"] != sum(t == p for t, p in track_pairs)
            or full["frame_correct"] != sum(t == p for t, p in frame_pairs)
            or full["frames"] != len(expected) or full["tracklets"] != len(val)
            or by_policy["5", 0.]["correct"] != sum(v for (a, _), v in five_full.items() if a)):
        raise ValueError("Saved summary differs from the crop-level readback")
    result = dict(scope="known-number training-release validation tracklets",
                  frame_sha256=sha(frames), replay_summary_sha256=sha(run/"summary.json"),
                  frames=len(scores), tracklets=len(val), frame_report=class_report(frame_pairs),
                  tracklet_report=class_report(track_pairs),
                  frame_max_softmax=reliability((conf, pred == gt[name.split("/")[2]])
                                                for name, (pred, conf) in scores.items()),
                  tracklet_winning_vote_share=reliability(track_conf),
                  five_vs_full=dict(both_correct=five_full[True,True], five_only=five_full[True,False],
                                    full_only=five_full[False,True], both_wrong=five_full[False,False]),
                  retrospective_prefix=dict(order="numeric frame ID, all frames, cutoff zero",
                                            median_first_stable_prefix=median(i for i, _, _ in stable),
                                            max_first_stable_prefix=max(i for i, _, _ in stable),
                                            final_correct=sum(ok for _, ok, _ in stable),
                                            same_final_as_lexical=sum(same for _, _, same in stable)),
                  coverage=[dict(budget=r["budget"], threshold=r["threshold"],
                                 coverage=r["accepted"]/r["tracklets"], abstained=r["tracklets"]-r["accepted"],
                                 selective_accuracy=r["correct"]/r["accepted"] if r["accepted"] else None)
                            for r in by_policy.values()])
    if historical is not None:
        source = json.loads(historical.read_text(encoding="utf-8"))
        old = {r["player"]:(r["gt"],r["pred"],r["frames"]) for r in source["misclassified"]}
        result["historical_readback"] = dict(source_sha256=sha(historical), recorded_errors=len(old),
                                             replay_errors=len(errors), same_error_ids=old.keys() == errors.keys(),
                                             same_error_ids_labels_predictions_and_sizes=old == errors,
                                             reported_frame_accuracy_percent=source["per_frame_acc"],
                                             replay_frame_accuracy_percent=100*full["frame_correct"]/full["frames"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="New aggregate JSON file")
    parser.add_argument("--historical", type=Path, help="Original voting_eval_results.json")
    args = parser.parse_args()
    result = analyze(args.zip, args.run, args.historical)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
