"""Audit tracking summaries and anonymous detections from an official SoccerNet train split."""

import argparse
import configparser
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

GROUPS = ("deepreid_raw", "deepreid_post", "deepreid_ft", "deepreid_ft_post")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_boxes(path):
    boxes, identifiers, confidences = Counter(), set(), set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            frame, obj, x, y, w, h, score = map(float, row[:7])
            if not all(math.isfinite(v) for v in (frame, x, y, w, h, score)):
                raise ValueError(f"Invalid MOT row in {path}")
            boxes[(frame, x, y, w, h)] += 1
            identifiers.add(obj)
            confidences.add(score)
    return boxes, identifiers, confidences


def audit_sequences(root, expected):
    names = sorted(p.name for p in root.glob("SNMOT-*") if p.is_dir())
    if not expected or set(names) != set(expected) or len(expected) != len(names):
        raise ValueError("Official sequence directories must exactly match the frozen seqmap")
    order = names.copy()
    random.Random(42).shuffle(order)
    held_out = set(order[:10])
    rows = []
    for name in names:
        seq = root/name
        gt_file, det_file = seq/"gt/gt.txt", seq/"det/det.txt"
        gt, ids, _ = read_boxes(gt_file)
        det, anon_ids, conf = read_boxes(det_file)
        info = configparser.ConfigParser(interpolation=None)
        info.read(seq/"gameinfo.ini", encoding="utf-8-sig")
        rows.append(dict(sequence=name, game=info["Sequence"]["gameID"],
                         reid_default_split="query_gallery" if name in held_out else "train",
                         det_boxes=det.total(), gt_boxes=gt.total(), track_ids=len(ids),
                         exact_frame_box_matches=(gt & det).total(),
                         all_detection_ids_anonymous=anon_ids == {-1}, all_confidences_one=conf == {1},
                         gt_sha256=sha(gt_file), det_sha256=sha(det_file)))
    return rows


def verify_counts(row):
    gt = row["CLR_TP"] + row["CLR_FN"]
    mota = 100 * (1 - (row["CLR_FN"] + row["CLR_FP"] + row["IDSW"]) / gt)
    idf1 = 100 * 2 * row["IDTP"] / (2*row["IDTP"] + row["IDFP"] + row["IDFN"])
    for key, value in (("MOTA", mota), ("IDF1", idf1)):
        if not math.isclose(value, row[key], abs_tol=.00051, rel_tol=0):
            raise ValueError(f"{key} mismatch between counts and displayed percent")
    return dict(gt_boxes=int(gt), mota_percent=mota, idf1_percent=idf1)


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), layout="constrained")
    for key, ax in zip(["HOTA", "IDF1", "IDSW"], axes.flat):
        for group, label, color, style in zip(GROUPS,
                  ["Pretrained", "Pretrained + post", "Fine-tuned", "Fine-tuned + post"],
                  ["#156581", "#156581", "#af511d", "#af511d"], ["-", "--", "-", "--"]):
            data = sorted(summary[group], key=lambda x: x["w_app"])
            ax.plot([100*r["w_app"] for r in data], [r[key] for r in data],
                    marker="o", ms=3, color=color, linestyle=style, label=label)
        ax.set(xlabel="Nominal appearance weight (%)", ylabel=key + (" (%)" if key != "IDSW" else " (count)"))
    axes[0, 0].legend(fontsize=8)
    ax = axes[1, 1]
    ax.plot(45, 31 + 58.478193 / 60, "o", color="#af511d")
    ax.set(xlim=(18, 52), ylim=(0, 40), xlabel="Nominal appearance weight (%)",
           ylabel="Logged full-run time (min)")
    ax.annotate("Fine-tuned, 57 sequences\nOne timing record", (45, 31.97),
                xytext=(-125, -24), textcoords="offset points", fontsize=9)
    fig.suptitle("Historical tracking sweeps · summary records")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Recovered ai directory")
    parser.add_argument("train", type=Path, help="Official SN-Tracking-2023 train/ directory")
    parser.add_argument("output", type=Path, help="New results directory")
    args = parser.parse_args()
    ar = args.archive
    summary_path = ar/"outputs/soccernet_results/ARTIFACTS/PROD_METRICS.json"
    details = ar/"outputs/soccernet_results/deepreid_results.json"
    summary = json.loads(summary_path.read_text())
    row, = json.loads(details.read_text())
    counts = verify_counts(row)
    seqmap = ar/"TrackEval/data/seqmaps/soccernet_train.txt"
    rows = audit_sequences(args.train, seqmap.read_text().split()[1:])
    log = ar/"outputs/w55_45_ft_log.txt"
    # Only the archived run with this exact scope carries a timing measurement.
    log_text = log.read_text(encoding="utf-16")
    if "0:31:58.478193" not in log_text or "57/57 sequences" not in log_text or "deepreid_w55_45_ft" not in log_text:
        raise ValueError("Historic timing log differs from the audited source")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"sequence-audit.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    games = {}
    for split in ("train", "query_gallery"):
        games[split] = sorted({r["game"] for r in rows if r["reid_default_split"] == split})
    result = dict(official_revision="3777f456d908570e10b19e7354744640e77c351e",
                  record_type="geometry audit and historical scalar arithmetic", sequences=len(rows),
                  detection_boxes=sum(r["det_boxes"] for r in rows), gt_boxes=sum(r["gt_boxes"] for r in rows),
                  exact_frame_box_matches=sum(r["exact_frame_box_matches"] for r in rows),
                  anonymous_ids_all=all(r["all_detection_ids_anonymous"] for r in rows),
                  confidence_one_all=all(r["all_confidences_one"] for r in rows),
                  default_split_games=games, shared_game_ids=sorted(set(games["train"]) & set(games["query_gallery"])),
                  historical_50_50_ft_counts=counts,
                  input_sha256={str(p.relative_to(ar).as_posix()): sha(p) for p in (summary_path, details, seqmap, log)})
    (args.output/"audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    with (args.output/"historical-sweep.csv").open("x", newline="", encoding="utf-8") as handle:
        columns = ["group","tracker_name","w_iou","w_app","HOTA","IDF1","MOTA","IDSW"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for group in GROUPS:
            for item in sorted(summary[group], key=lambda r: r["w_app"]):
                writer.writerow({"group":group, **item})
    plot(summary, args.output/"historical-sweep.png")


if __name__ == "__main__":
    main()
