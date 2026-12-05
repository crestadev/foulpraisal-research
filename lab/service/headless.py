"""Command line entry point for the standalone headless pipeline.

  python -m service.headless VIDEO OUT [--calibration FILE] [--jersey RECIPE[:FOLD]] [--arms 1 5 25] [--full-jersey] [--no-annotate]
  python -m service.headless --reanalyse OUT --calibration FILE        (new calibration, no models run)

Set FOULPRAISAL_ORIGINAL_AI to the read-only original application's ai directory. Run it from the lab directory.
The calibration file is either one payload (image_points, pitch_points, court_length, court_width) for segment 0, or {"segments": {"0": payload, ...}}.
Only process footage that is authorised for processing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .jersey import inference as jr
from .pipeline import run, stages


def load_calibrations(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    return data["segments"] if "segments" in data else {"0": data}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?")
    p.add_argument("out", nargs="?")
    p.add_argument("--calibration")
    p.add_argument("--jersey", help="historical, or RECIPE:FOLD with RECIPE in whole_number, digit_head, colour_augmented_digit_head and FOLD in 4, 6, 9")
    p.add_argument("--arms", type=int, nargs="+", default=[1, 5, 25])
    p.add_argument("--full-jersey", action="store_true")
    p.add_argument("--no-annotate", action="store_true")
    p.add_argument("--constant-fps", type=float)
    p.add_argument("--reanalyse", metavar="OUT")
    a = p.parse_args(argv)
    calibrations = load_calibrations(a.calibration)
    config = run.PipelineConfig(jersey_arms=tuple(a.arms), jersey_full=a.full_jersey, annotate=not a.no_annotate, constant_fps=a.constant_fps)
    if a.reanalyse:
        run.reanalyse(a.reanalyse, calibrations, config)
        return 0
    if not (a.video and a.out):
        p.error("VIDEO and OUT are required")
    reader = None
    if a.jersey:
        recipe, _, fold = a.jersey.partition(":")
        reader = jr.JerseyReader(jr.JerseyModel(jr.select_model(recipe, fold or None)))
    result = run.run_pipeline(a.video, a.out, stages.YoloDetector(), stages.ReidEmbedder(), config, reader, calibrations)
    print(json.dumps(result["manifest"]["processing"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
