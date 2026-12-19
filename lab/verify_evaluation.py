"""Recompute a completed local evaluation from its locked labels and saved window scores."""
import argparse
import csv
from pathlib import Path

from service import evaluation, spotting
from service.api import evaluations
from service.api.store import read_json


def verify(directory, expected_cohort=None):
    directory = Path(directory)
    job = read_json(directory / "job.json", {})
    if job.get("status") != "succeeded" or job.get("type") != "foul_evaluation":
        raise ValueError("A successful evaluation job directory is required.")
    cohort = evaluation.Cohort.model_validate(read_json(directory / "cohort.json"))
    registration = evaluations.registration(cohort)
    report = read_json(directory / "evaluation.json")
    if (not report or report["registration"] != registration or job["config"] != registration
            or report["evaluation_id"] != job["id"] or report["protocol"] != evaluation.PROTOCOL
            or expected_cohort is not None and registration["cohort_sha256"] != expected_cohort):
        raise ValueError("Registration, code or protocol mismatch. Use the original checkout and locked cohort.")
    candidates = {}
    if len(report["recordings"]) != len(cohort.matches):
        raise ValueError("Incomplete recording inventory.")
    for match, record in zip(cohort.matches, report["recordings"], strict=True):
        scan = read_json(directory / f"scan-{match.video_id}.json")
        if not scan or evaluations.recording_record(match, scan) != record:
            raise ValueError("Saved scan does not match the report.")
        evaluations.check_scan(match, scan)
        windows = scan["windows"]
        if any(w["index"] != i for i, w in enumerate(windows)):
            raise ValueError("Invalid window order.")
        indices = spotting.select_peaks(windows)
        if indices != scan["candidate_indices"]:
            raise ValueError("Saved candidates differ from the frozen peak rule.")
        candidates[match.match_id] = [windows[i] for i in indices]
    replay = evaluation.evaluate(cohort, candidates)
    if any(report[k] != value for k, value in replay.items()):
        raise ValueError("Recomputed events, metrics or intervals disagree with the report.")
    for table, rows in (("events", replay["ledger"]), ("matches", replay["matches"])):
        fields = evaluations.EVENT_FIELDS if table == "events" else list(rows[0])
        expected = [[str(r[k]) if r[k] is not None else "" for k in fields] for r in rows]
        with (directory / evaluations.EXPORTS[table]).open(encoding="utf-8", newline="") as stream:
            if list(csv.reader(stream)) != [fields, *expected]:
                raise ValueError(f"The {table} CSV does not match the recomputed rows.")
    return len(cohort.matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_directory", type=Path)
    parser.add_argument("--cohort-sha256", help="Digest saved separately at registration")
    args = parser.parse_args()
    try:
        count = verify(args.job_directory, args.cohort_sha256)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Verified peaks, event matching, summaries, intervals and CSVs for {count} match(es).")
