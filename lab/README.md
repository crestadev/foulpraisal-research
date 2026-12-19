# Foulpraisal Research Lab

A local demonstration of the Foulpraisal football analysis pipeline, built on the corrected components from this research repository. It runs detection, tracking, appearance matching, camera compensation, pitch calibration, movement statistics, estimated ball control and advisory jersey recognition on one machine, and keeps the raw output of every stage inspectable.

It is a demonstration and an inspection tool, not a research result and not a product. The findings of the project are in the experiments and reports of the parent repository. Here, physical measurements are only as good as the calibration, jersey readers are development evidence, and nothing is an accuracy benchmark. See [Limitations](#limitations).

![Current Match Analytics view showing clearly labelled synthetic demonstration output](baseline/results/screenshots/04-analytics.png)

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>Vite, Tailwind, Recharts"] -->|"/api (localhost)"| API["FastAPI service<br/>uploads, jobs, calibration"]
    API --> Q["Single-worker queue<br/>progress, cancel, retry"]
    Q --> P["Headless pipeline<br/>service/pipeline"]
    P --> D["Object detector<br/>YOLO26 or scripted demo"]
    D --> T["Multi-object tracking<br/>ByteTrack"]
    D --> E["Person ReID<br/>OSNet appearance embeddings"]
    E --> T
    T --> J["Jersey readers<br/>advisory tracklet comparison"]
    P --> C["Camera motion compensation<br/>chained homographies per shot"]
    L["Manual pitch landmarks"] --> K["Pitch calibration<br/>homography and diagnostics"]
    D --> R[("Raw inference records<br/>JSONL, CSV, JSON")]
    T --> R
    J --> R
    C --> R
    K --> R
    R --> A["Movement analytics<br/>observed distance, speed, coverage"]
    R --> B["Ball-control estimate<br/>closest-player heuristic"]
    A --> O["Match and tactical views<br/>tables, paths, heatmaps"]
    B --> O
    A --> EX["Report and exports"]
    API -->|"read only"| FINDINGS[("Research records<br/>docs, results, experiments")]
    ORIG[("Original application<br/>read-only models and modules")] -.-> D
    ORIG -.-> E
    CK[("Private research checkpoints<br/>runs/")] -.-> J
```

Stages write to disk, not memory: frames are decoded one at a time and the analytics read the saved raw records. A camera shot can therefore be recalibrated, and every statistic recomputed, without repeating any inference.

## Features

The interface has six sections.

| Section | What it does |
|---|---|
| Overview and Analysis | Upload, optional pitch calibration, analysis settings with defaults (detector, tracker and jersey model under *Advanced settings*), staged progress, cancel and retry, original and annotated playback. The annotated video shows each player's speed (km/h) and distance so far (m), or N/A when there is no valid measurement |
| Pitch Calibration | Pair pitch landmarks with points on a video frame, before or after the analysis. Pitch size, camera shot selection, undo and reset, a live preview of the projected pitch lines, and an *Advanced diagnostics* panel with the point table, residuals, probe mode and homography |
| Match Analytics | Player table, observed distance, speed and threshold-based sprint counts, ball-control estimate with an explicit unknown share, team comparison, leaderboards, speed-distance scatter, speed over time, coverage and the reasons measurements are missing |
| Tactical Analysis | Bird's-eye positions, trajectories, team heatmaps, team, player and time filters |
| Player review | Select a track in the video, follow it on the pitch, inspect speed and distance by frame, and record team or identity corrections |
| Research Lab | Raw inference inspector (frame records, tracks, camera registration, projection status, jersey candidates), comparison of the four jersey readers on the same tracklets (agreement, never accuracy), and the repository's figures, protocols and reports, read only |

Missing measurements are shown as N/A or a dash, never as zero. Distances are observed valid distance, never full-match totals. Extrapolated coordinates are excluded from trusted statistics.

The screenshots show the earlier five-section interface with a generated 120-frame clip. That run used scripted positions and detections, OSNet appearance matching and no jersey recognition. The metrics illustrate the interface only. All frames are synthetic.

| | |
|---|---|
| ![Workspace](baseline/results/screenshots/01-workspace.png) | ![Calibration](baseline/results/screenshots/03-calibration-reanalysed.png) |
| ![Tactical analysis](baseline/results/screenshots/05-tactical.png) | ![Raw inference inspector](baseline/results/screenshots/06-inspector.png) |
| ![Research experiment interface](baseline/results/screenshots/07-experiments.png) | |

The multi-view foul-recognition experiments are a separate research stream and are not run by this demonstration pipeline.

## Requirements

- Windows or Linux, Python 3.12, and an NVIDIA GPU is recommended (CPU works but is slow). Developed on an RTX 5070 Ti with CUDA 12.8.
- Uploaded videos require the **read-only original application** for its detector, ReID and tracker. Point `FOULPRAISAL_ORIGINAL_AI` at its `ai` directory. The Lab never modifies it.
- To explore the generated demo without private weights, leave `FOULPRAISAL_ORIGINAL_AI` unset. Create a synthetic clip, select **Calibrate pitch**, fill in the known points, save and analyse with shirt reading off. Positions and track IDs come from the generator. The Lab still computes camera registration, calibrated movement, charts and exports. This path provides no evidence about detector or tracker performance.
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

Set `FOULPRAISAL_ORIGINAL_AI` to the `ai` folder of the original application, then run the launcher from the repository root.

Command Prompt:

```
set FOULPRAISAL_ORIGINAL_AI=C:\path\to\original\ai
lab\start.cmd
```

PowerShell:

```
$env:FOULPRAISAL_ORIGINAL_AI = "C:\path\to\original\ai"
.\lab\start.cmd
```

The launcher looks for Python in this order: an argument (`lab\start.cmd "C:\path\to\python.exe"`), `FOULPRAISAL_PYTHON`, `.venv\Scripts\python.exe`, the `py` launcher, then `python` on the PATH. It uses packages installed with `--target` from `FOULPRAISAL_SITE` or `.venv\demo`, checks that the interpreter and the required packages are present, and says what is missing before it starts. Open <http://127.0.0.1:8765/>.

On another system, run from the `lab` directory with `PYTHONPATH` pointing at the installed packages:

```
FOULPRAISAL_ORIGINAL_AI=/path/to/original/ai PYTHONPATH=../.venv/demo python -m service.api
```

The service binds to localhost only, has no accounts, and keeps all data under the git-ignored `lab/data`. Set `FOULPRAISAL_MAX_UPLOAD_MB`, `FOULPRAISAL_HOST`, `FOULPRAISAL_PORT` or `FOULPRAISAL_LAB_DATA` to change the defaults. A running service has to be restarted to pick up code changes.

For frontend development run `npm run dev` in `lab/frontend` (port 5173, proxies `/api`).

Without the interface, the headless pipeline is `python -m service.headless VIDEO OUT [--calibration FILE] [--jersey digit_head:6]`, and `--reanalyse OUT --calibration FILE` recomputes from saved records.

## Workflow

1. **Upload** a video and confirm you are allowed to process it. *Create a synthetic demonstration clip* gives a generated scene with known trajectories; its detections are scripted and labelled as not a model.
2. **Calibrate the pitch** (recommended). Choose a frame with clear pitch lines, click a landmark on the pitch diagram and then the same landmark in the video. Four points are the minimum; six or more, spread over the visible pitch, make the result checkable. Without a calibration the analysis still tracks players but reports no distance or speed.
3. **Analyse.** The synthetic demo works without private model files. For uploaded footage, check the available models and settings before starting.
4. **Review a player.** Click a player in the Match Analytics table, a dot in Tactical Analysis or a box in Player review. Step through the video or use the chart to inspect a frame. Switch between speed and cumulative distance. The chart loads up to 600 frames at a time.
5. **Check the measurements.** *In view* counts the duration of frames containing the track. *Measured time* counts valid intervals between observations. Select a gap to see why a value is missing. Older jobs may lack detailed reasons or visibility data.
6. **Record corrections** by assigning a team and player code to a frame range. You can undo assignments and download the review history as JSON. These annotations appear in Player review. Original track IDs and aggregate statistics stay unchanged.
7. **Download results** from Overview. Use `tracks.csv` to check the per-frame values. Outdated exports stay disabled until refreshed.

After analysis you can select landmarks across several registered frames of the same camera shot. Each point retains its source frame. Check the pitch lines and highlighted region before saving. Recalibration recomputes statistics from saved tracks without rerunning detection. The annotated video is marked stale and redrawn on demand.

## Tests

### Phase 2 verification

| Working directory | Command | Result |
|---|---|---|
| Repository root | `python -B -m unittest discover -s lab/tests` | 122 passed |
| Repository root | `python -B -m unittest discover -s tests` | 68 passed |
| `lab/frontend` | `npm test` | 27 passed |
| `lab/frontend` | `npm run build` | Passed |

The browser check used a 120-frame synthetic clip with private models disabled. It covered calibration, playback, player selection, chart navigation, links from the table and map, and saving and undoing a correction. At frame 60 (2.002 s), track 3 showed 10.90 km/h and 6.09 m, matching the CSV at display precision. This checks consistency between views. Real-footage accuracy and full-match responsiveness remain unverified.

### Historical integration results

The table below preserves an earlier run. A subsequent calibration-only rerun passed all 20 tests.

| Suite | Tests | Result |
|---|---:|---|
| Compatibility shim | 3 | pass |
| Calibration | 20 | **2 failures, 2 errors** |
| Camera compensation | 18 | pass |
| Movement statistics | 19 | pass |
| Jersey interface and research-code parity | 14 | pass |
| Integrated pipeline | 16 + 2 | pass |
| API endpoints | 12 | pass |
| Frontend unit tests (`npm test`) | 17 | pass |
| Repository suite (research code, safety) | 68 | passed in the earlier run; not recorded in the final run |

Synthetic results against the original implementation are in `baseline/results/`: calibration and movement before and after, jersey inference parity (bit-identical on all ten checkpoints), and an integrated synthetic run. The real-footage smoke test is blocked on footage authorisation (see FOOTAGE.md).

## Limitations

The full list is in [LIMITATIONS.md](LIMITATIONS.md) and the footage record in [FOOTAGE.md](FOOTAGE.md). In short:

- **Footage.** Quantitative checks use synthetic scenes with known truth, and none is an accuracy benchmark. Two real clips were run locally to diagnose the camera and calibration code. Permission to process or publish them is not established, nothing derived from them is published, and they are not an evaluation.
- **Calibration coverage.** A calibration is trusted only inside the region its landmarks span. Marking a small part of the pitch, such as one penalty area (about 5%), leaves most players outside it, and they show N/A. This is deliberate, because outside that region the projection is an extrapolation. Residuals measure consistency, not physical accuracy, and geometry cannot detect every incorrect pairing.
- **Camera compensation.** Each frame is registered to its shot by a homography, with measured uncertainty. Heavy motion blur, strong zoom, replays and cuts can end a shot, and a new shot needs its own calibration. The original application applies a per-frame translation that never reports failure; the Lab withholds a measurement when the camera position is unknown, so it reports N/A where the original reports a number. Registration has not been checked against ground truth on real footage.
- **Jersey generalisation.** The readers reach their published figures only on research crops of matches the historical model was fitted on. Cross-match accuracy was markedly lower and no independent validation exists. Predictions are advisory and never replace a tracker ID.
- **Team assignment** is two-colour clustering; team numbers are arbitrary.
- **Local service.** No authentication, one job at a time, not hardened for network exposure.

## Third-party notices and licensing

This table summarises licences for orientation. Check the terms of every component before redistributing; it is not legal advice.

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

**Unresolved obligations.** The repository does not yet contain a licence file, so it grants no permission to reuse the code. Before it is published as open source or the Lab is offered to others, the following need a decision:

- The terms of the original Foulpraisal application and of the detector and appearance weights it ships have not been verified here. They are used in place and are not redistributed.
- Ultralytics YOLO is AGPL-3.0. Distributing the Lab, or running a modified version for others over a network, carries source obligations unless a commercial licence is held.
- `imageio-ffmpeg` bundles an FFmpeg executable with libx264 (GPL). Redistributing it carries GPL obligations.
- SoccerNet data and the research checkpoints fitted on it are held privately under the dataset's access terms.
- Permission to process or publish the candidate footage is not established ([FOOTAGE.md](FOOTAGE.md)).

Footage, survey data, model weights and credentials are never part of the repository. `tests/test_repository_safety.py` enforces this.

