# Foulpraisal Research Lab

A standalone, local-first demonstration of the Foulpraisal football analysis pipeline, built on the corrected components from this research repository. It runs detection, tracking, appearance matching, camera compensation, pitch calibration, movement statistics, estimated ball control and advisory jersey recognition on one machine, and keeps the raw output of every stage inspectable.

It is a research instrument, not a product. Jersey readers are development evidence, physical measurements are only as good as the calibration, and nothing here is an accuracy benchmark. See [Limitations](#limitations).

![Analytics view](baseline/results/screenshots/04-analytics.png)

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>Vite, Tailwind, Recharts"] -->|"/api (localhost)"| API["FastAPI service<br/>uploads, jobs, calibration"]
    API --> Q["Single-worker queue<br/>progress, cancel, retry"]
    Q --> P["Headless pipeline<br/>service/pipeline"]
    P --> D["YOLO26 detector"]
    P --> T["ByteTrack + OSNet appearance"]
    P --> C["Camera compensation<br/>translation, segments"]
    P --> J["Jersey readers<br/>service/jersey"]
    P --> R[("Raw records<br/>JSONL, CSV, JSON")]
    R --> A["Analytics<br/>calibration, movement, ball control"]
    A --> E["Report and exports"]
    API -->|"read only"| X[("Research records<br/>docs, results, experiments")]
    ORIG[("Original application<br/>read-only models and modules")] -.-> D
    ORIG -.-> T
    CK[("Private research checkpoints<br/>runs/")] -.-> J
```

Stages write to disk, not memory: frames are decoded one at a time and the analytics read the saved raw records. A camera segment can therefore be recalibrated and every statistic recomputed without repeating any inference.

## Features

| Area | What it does |
|---|---|
| Workspace | Drag-and-drop upload, detector and tracker settings, jersey model with an explicit held-out-match fold, frame budgets 1, 5, 25 and full tracklet, staged progress, cancel and retry, original and annotated playback with selectable layers |
| Pitch calibration | One homography from your own image and pitch points, configurable pitch size, per-segment calibration, consistency assessment, reprojection diagnostics, probe mode, extrapolation and invalid-projection warnings, reanalysis without detection |
| Analytics | Player table, ball-control estimate with an explicit unknown share, team comparison, leaderboards, speed-distance scatter, speed over time, coverage and missing-data reasons |
| Tactical | Bird's-eye positions, trajectories, team heatmaps, team, player and time filters |
| Raw inference | Paginated frame records, track and team data, appearance diagnostics, camera offsets, projection status, jersey candidates, movement observations, stage provenance |
| Experiments | Compare the four jersey readers on the same tracklets: checkpoint identity, fitting exposure, frame budget, inference time, disagreements. Agreement, never accuracy |
| Research | The repository's figures, protocols, results, manuscript and limitations, read only |

Missing measurements are shown as a dash, never as zero. Distances are observed valid distance, never full-match totals. Extrapolated coordinates are excluded from trusted statistics.

| | |
|---|---|
| ![Workspace](baseline/results/screenshots/01-workspace.png) | ![Calibration](baseline/results/screenshots/03-calibration-reanalysed.png) |
| ![Camera cut segments](baseline/results/screenshots/10-calibration-camera-cut.png) | ![Tactical](baseline/results/screenshots/05-tactical.png) |
| ![Inspector](baseline/results/screenshots/06-inspector.png) | ![Experiments](baseline/results/screenshots/07-experiments.png) |

## Requirements

- Windows or Linux, Python 3.12, and an NVIDIA GPU is recommended (CPU works but is slow). Developed on an RTX 5070 Ti with CUDA 12.8.
- The **read-only original application**, for its detector, ReID and tracker code and weights. Point `FOULPRAISAL_ORIGINAL_AI` at its `ai` directory. It is never modified.
- **Private checkpoints** (never committed):

  | File | Location |
  |---|---|
  | Detector `yolo_detection/best.pt` | `<original>/ai/using_models/` |
  | Fine-tuned OSNet `reid/osnet_x0_25_soccernet.pth` | `<original>/ai/using_models/` |
  | Historical `jersey/jersey_efficientnet_b0.pth` | `<original>/ai/using_models/` |
  | Nine research checkpoints `weights-epoch-15.pt` (whole-number, digit head, colour-augmented digit head, folds 4, 6, 9) | `runs/jersey-lomo-001`, `jersey-digit-001`, `jersey-colour-001` under `run/fold-N/` |

  Each checkpoint is verified against a published SHA-256 before it is loaded. A missing file disables that model and the interface says so.
- Node.js 22 for the frontend build. A user-level install is enough; none is required to run a prebuilt `frontend/dist`.

## Install

```
python -m pip install --target .venv/demo -r lab/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
cd lab/frontend
npm install
npm run build
```

`lab/requirements.lock.txt` records the environment that produced the results below. `torchreid` needs `gdown` and `tensorboard`, both pinned. `cython_bbox` cannot be built without a C compiler, so `lab/compat/cython_bbox.py` provides a pure-NumPy replacement.

## Start

Run from the `lab` directory:

```
set FOULPRAISAL_ORIGINAL_AI=<path to original application>\ai
set PYTHONPATH=<repository>\.venv\demo
python -m service.api
```

Open <http://127.0.0.1:8765/>. `start.cmd` does the same. The service binds to localhost only, has no accounts, and keeps all data under the git-ignored `lab/data`. Set `FOULPRAISAL_MAX_UPLOAD_MB`, `FOULPRAISAL_HOST`, `FOULPRAISAL_PORT` or `FOULPRAISAL_LAB_DATA` to change defaults.

For frontend development run `npm run dev` in `lab/frontend` (port 5173, proxies `/api`).

Without the interface, the headless pipeline is `python -m service.headless VIDEO OUT [--calibration FILE] [--jersey digit_head:6]`, and `--reanalyse OUT --calibration FILE` recomputes from saved records.

## Demonstration workflow

1. **Workspace**: choose *Generate synthetic demonstration* (a generated scene with known trajectories; detections are scripted and labelled as not a model). Pick a jersey model and a fold, then *Run analysis*. The appearance and jersey stages are real model inference.
2. **Pitch calibration**: *Demo points* fills the true correspondences. Save, then *Reanalyse*. The annotated video turns stale and is re-rendered on demand from the Workspace.
3. **Analytics**, **Tactical** and **Raw inference** show the calibrated results and their provenance.
4. **Experiment laboratory** compares jersey readers on the same tracklets.

Uploading footage requires a confirmation that you are authorised to process it.

## Tests

Run with the demo environment; the lab test files are scripts (`python lab/tests/test_x.py`).

| Suite | Tests |
|---|---|
| Repository suite (research code, safety) | 68 |
| Compatibility shim | 3 |
| Calibration | 16 |
| Camera compensation | 12 |
| Movement statistics | 19 |
| Jersey interface and research-code parity | 14 |
| Integrated pipeline | 14 + 2 |
| API endpoints | 11 |
| Frontend unit tests (`npm test`) | 7 |

Synthetic results against the original implementation are in `baseline/results/`: calibration and movement before and after, jersey inference parity (bit-identical on all ten checkpoints), and an integrated synthetic run. The real-footage smoke test is blocked on footage authorisation (see FOOTAGE.md).

## Limitations

The full list is in [LIMITATIONS.md](LIMITATIONS.md) and the footage record in [FOOTAGE.md](FOOTAGE.md). In short:

- **No real footage has been processed.** Authorisation for both candidate clips is not established. Every result shown comes from synthetic scenes with known truth, and none is an accuracy benchmark.
- **Jersey readers** reach their published figures only on the research crops of matches the historical model was fitted on. Cross-match accuracy was markedly lower and no independent validation exists. Predictions are advisory and never replace a tracker ID.
- **Camera model** is translation only. Zoom, strong perspective, cuts and tracking loss end a calibrated segment, which then needs its own calibration.
- **Calibration residuals** measure consistency, not physical accuracy. Geometry cannot detect every incorrect pairing.
- **Team assignment** is two-colour clustering; team numbers are arbitrary.
- **Local service**: no authentication, one job at a time, not hardened for network exposure.

## Third-party notices

This table summarises licences for orientation. Check the terms of every component before redistributing, and this is not legal advice.

| Component | Licence | Note |
|---|---|---|
| Ultralytics YOLO | AGPL-3.0 (commercial licence available) | Used for the detector. Offering a modified or networked version to others carries AGPL source obligations. |
| ByteTrack, deep-person-reid (torchreid) | MIT | Bundled in the original application and used in place |
| PyTorch, torchvision, NumPy, SciPy, scikit-learn, pandas | BSD-3-Clause | |
| OpenCV (`opencv-python`) | Apache-2.0 | Wheels include an FFmpeg build under LGPL |
| imageio-ffmpeg | BSD-2-Clause | Bundles an FFmpeg executable with libx264, which is GPL. Redistributing it carries GPL obligations |
| FastAPI, Starlette, Uvicorn, pydantic, httpx | MIT / BSD-3-Clause | |
| React, React Router, Recharts, Tailwind CSS, Vite, Vitest | MIT | |
| lucide-react | ISC | |
| Node.js | MIT | Portable copy used only for building the frontend |
| SoccerNet data (tracking and jersey releases) | Dataset terms, access conditions apply | Held privately; never committed |
| ImageNet-pretrained EfficientNet-B0 weights | Per the torchvision weights licence | Initialisation of the research refits |
| Foulpraisal logo and original component patterns | Original Foulpraisal application | From the original Foulpraisal application (same project) |

Footage, survey data, model weights and credentials are never part of the repository. `tests/test_repository_safety.py` enforces this.

