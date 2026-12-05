"""Run the integrated pipeline on a synthetic video (known truth, scripted detections) and record counts, timings and memory.

Detections are scripted and labelled as such; appearance and jersey stages are real model inference. No footage is processed.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "tests")]
from service.pipeline import report as rp  # noqa: E402,F401
from test_pipeline import Scene, execute, read_csv, strict_json, truth_map, VELOCITY  # noqa: E402

RESULTS = LAB / "baseline" / "results"


def main():
    with tempfile.TemporaryDirectory() as d:
        scene = Scene(d, frames=90)
        summary = {}
        for mode, calibrations in (("calibrated", {"0": scene.payload()}), ("uncalibrated", None)):
            out = Path(d) / mode
            execute(scene, out, calibrations, jersey=True, annotate=(mode == "calibrated"))
            report, manifest = strict_json(out / "report.json"), strict_json(out / "manifest.json")
            rows = read_csv(out / "tracks.csv")
            errors = []
            for tid, k in truth_map(scene, rows).items():
                p = report["players"][str(tid)]
                if p["observed_distance_m"] is not None:
                    errors.append(abs(p["observed_distance_m"] - float(np.linalg.norm(VELOCITY[k])) * p["observed_seconds"]))
            jersey = strict_json(out / "raw" / "jersey.json")
            statuses = {}
            for t in jersey["tracks"].values():
                for arm, r in t["arms"].items():
                    statuses[f"{arm}:{r['status']}"] = statuses.get(f"{arm}:{r['status']}", 0) + 1
            summary[mode] = dict(
                frames=manifest["input"]["frames"], tracks=len(report["players"]), measured_players=sum(p["status"] == "measured" for p in report["players"].values()),
                distance_error_m_max=max(errors) if errors else None, distance_error_m_mean=float(np.mean(errors)) if errors else None,
                camera_state_counts=report["camera"]["state_counts"], ball_control=report["ball_control"], jersey_status_counts=statuses,
                stages={k: (v if k != "jersey" else {kk: v[kk] for kk in ("recipe", "fold", "checkpoint_sha256", "precision")}) for k, v in manifest["stages"].items()},
                processing=dict(seconds=manifest["processing"]["seconds"], ms_per_frame=manifest["processing"]["ms_per_frame"],
                                peak_process_memory_mb=manifest["processing"]["peak_process_memory_mb"],
                                peak_gpu_allocated_mb=manifest["processing"]["peak_gpu_allocated_mb"]),
                files=sorted(p.name for p in out.iterdir() if p.is_file()))
    result = dict(scope="Synthetic video with scripted detections. Appearance and jersey stages are real model inference. No footage.", runs=summary)
    (RESULTS / "pipeline-synthetic-run.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({m: {k: v for k, v in s.items() if k in ("tracks", "measured_players", "distance_error_m_max", "jersey_status_counts")} for m, s in summary.items()}))


if __name__ == "__main__":
    main()
