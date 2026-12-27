# Foulpraisal Research Lab

Use the Lab to follow a player through a recording, check where a speed or distance estimate came from, or review a possible foul across camera angles. The React interface and FastAPI service run locally. The [research overview](../README.md) explains which results have been measured and which still need independent validation.

[Install](#install) · [Start](#start) · [Try the demo](#try-the-demo) · [Screenshots](#interface-examples) · [Workflow](#workflow) · [Tests](#tests) · [Limitations](#limitations)

![Match Analytics shows measured players, the unknown share of ball control, team comparisons and per-track coverage.](docs/screenshots/phase-6/match-analytics.png)

*The generated scene has eight scripted tracks. The Lab sees a ball in every frame but cannot assign control to either team. The unknown share is 100%.*

## Try the demo

1. Follow [Install](#install) and [Start](#start). Leave `FOULPRAISAL_ORIGINAL_AI` unset for a demo without private weights.
2. In **Overview and Analysis**, create a synthetic demonstration clip. Choose **Calibrate pitch**, fill in the known points and save them.
3. Use scripted positions, leave shirt reading off and run the analysis. In **Match Analytics**, select a player. Switch to **Distance** and move the time cursor to compare the video, pitch and chart.
4. Open **Research Lab → Raw inference** to inspect the frame behind a value. The demo supplies detections and IDs. The Lab computes camera registration, projection, movement and exports.

For real footage, check [permissions](FOOTAGE.md) and [local model requirements](#requirements) first. Reserve unseen evaluation matches **before** interactive review. [Scanning](#full-match-scan), [incident review](#foul-recognition) and [independent evaluation](#independent-evaluation) run separately from player analysis.

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>Vite, Tailwind, Recharts"] -->|"/api (localhost)"| API["FastAPI service<br/>uploads, jobs, calibration"]
    API --> Q["Single-worker queue<br/>progress, cancel, retry"]
    Q --> V["Selected incident<br/>1–4 camera views"]
    Q --> S["Full-match scan<br/>one recording, overlapping windows"]
    S --> F
    V --> F["Frozen R(2+1)D-18<br/>four V7c heads"]
    F --> I["Foul recognition<br/>samples, scores and JSON"]
    F --> W["Ranked moments<br/>timeline, previews and CSV"]
    W -->|review| V
    Q --> H["Locked cohort<br/>unseen full matches"]
    H --> S
    H -->|blinded labels| M["One-to-one event matching<br/>metrics and match-level intervals"]
    W -->|evaluation alerts| M
    Q --> P["Headless pipeline<br/>service/pipeline"]
    P --> D["Object detector<br/>YOLO26 or scripted demo"]
    D --> T["Multi-object tracking<br/>ByteTrack"]
    D --> E["Person ReID<br/>OSNet appearance embeddings"]
    E --> T
    T --> Roles["Resolve track roles<br/>retain frame labels"]
    Roles --> Players["Players and goalkeepers"]
    Players --> J["Optional jersey readers<br/>advisory suggestions"]
    P --> C["Camera motion compensation<br/>chained homographies per shot"]
    L["Manual pitch landmarks"] --> K["Pitch calibration<br/>homography and diagnostics"]
    D --> R[("Raw inference records<br/>JSONL, CSV, JSON")]
    Roles --> R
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
    ORIG -.-> F
    CK[("Private research checkpoints<br/>runs/")] -.-> J
```

The pipeline decodes frames one at a time and saves intermediate records to disk. Recalibration can recompute movement from those records without running the detector or tracker again. The Lab marks the previous video as stale until the overlay is redrawn.

## Features

The interface has seven sections.

| Section | What it does |
|---|---|
| Overview and Analysis | Upload, optional pitch calibration, analysis settings, progress, cancel and retry, original and annotated playback. The overview separates shirt suggestions from movement coverage. The video shows measured speed (km/h) and cumulative observed distance (m) when available. |
| Pitch Calibration | Pair pitch landmarks with points on a video frame, before or after the analysis. Pitch size, camera shot selection, undo and reset, a live preview of the projected pitch lines, and an *Advanced diagnostics* panel with the point table, residuals, probe mode and homography |
| Match Analytics | Player table, observed distance, speed and threshold-based sprint counts, ball-control estimate with an explicit unknown share, team comparison, leaderboards, speed-distance scatter, speed over time, coverage and the reasons measurements are missing |
| Tactical Analysis | Bird's-eye positions, trajectories, team heatmaps, team, player and time filters |
| Player review | Select a track in the video, follow it on the pitch, inspect speed and distance by frame, and record team or identity corrections |
| Foul recognition | Scan a match for possible fouls, review a play across camera angles or evaluate a held-out cohort against blinded event annotations |
| Research Lab | Raw inference inspector (frame records, tracks, camera registration, projection status, jersey candidates), comparison of the four jersey readers on the same tracklets (agreement, never accuracy), and the repository's figures, protocols and reports, read only |

### Shirt numbers and track labels

Shirt reading is optional. In annotated videos, `T` identifies a track and `~` marks an unverified shirt suggestion. Only accepted numbers appear. A low classifier score alone cannot establish whether a human could read the shirt.

**Visible digits** is an experimental option for dark numbers on bright shirts. On machines with the existing Windows Impact font, the interface enables it for new non-demo analyses using the historical reader. Turn it off to display the classifier decisions. Open a suggestion in Overview to step through its supporting frames and inspect an enlarged source crop in Player review. Repeated views can share the same error.

The API enables this option only with `visible_digits: true` and a configured jersey reader. It looks for printed shapes in the original player boxes and compares them with locally rendered digits. The comparison uses the entire track. The classifier still runs on its original frame budgets. Its outputs remain in `raw/jersey.json` under `arms` and the selected reference in `report.json` under `jersey_reference`. The separate visual vote log is under `visible_digits`. The active advisory drives the overview and video. Only a new analysis can change the reader.

Version 2 adds a second check when the local Bahnschrift font is also available. It looks for two strokes separated near both the top and bottom of the print and compares the region with blurred templates at different spacings. It can suggest a pair when the whole-number reader has too few matches. It can also veto a whole-number suggestion if the original proportions consistently favour one digit. Without the second font, the original reader remains available. The Lab downloads no fonts.

In `raw/jersey.json`, each active `visible_digits.matcher` is `whole` or `separated_pair`. When the fallback is evaluated, `visible_digits_alternate` keeps the other decision and its votes. The two histories are never pooled. For a suggested pair, `clear_support` counts the supporting frames that also beat all single-digit alternatives by the required margin. Check the supporting source frames before using a suggestion.

**Temporal jersey comparison** is a read-only experiment. From `lab` with the Lab Python environment, run `python compare_jersey_alignment.py data/jobs/JOB_ID --window 3` and repeat with `--window 5`. Use a completed Visible digits analysis with the authorized source available. The script checks the file hashes, reader settings and fonts. It prints JSON locally. Add `--details` for per-track support and evidence frames.

Each group contains distinct, consecutive observations of one track in one shot. The script aligns each neighboring shirt to the center using normalized correlation and a subpixel translation. It rejects weak registrations and never magnifies the shirt. A group supplies at most one observation to each method. The methods use the same groups and the original reader thresholds. They never pool votes or update the Lab.

On the 750-frame development clip, the saved reader suggested four numbers across 24 tracks. The table counts those suggestions retained when each method ran alone. No method added a suggestion on the other 20 tracks.

| Frames per group | Eligible groups | Center alone | Unaligned mean | Aligned mean | Aligned median | Aligned robust mean |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 4,082 | 2 | 0 | 1 | 1 | 1 |
| 5 | 2,081 | 1 | 0 | 0 | 0 | 0 |

Mean absolute green-channel differences from the center patch fell from 16.76 to 8.25 and from 19.48 to 9.18 on a 0–255 scale. This measures agreement on the same pixels used for registration. Groups also reduce the number of votes available. The clip lacks verified labels, so these counts only describe coverage. The Lab continues to use the original per-frame method.

### Reading the overlay

New overlays omit unavailable speed and distance fields. A measured zero remains visible. Overview counts each player or goalkeeper track once per visible frame, including positions outside the calibration. The projected observations export excludes those positions. Distance covers measured movement only. Gaps are never filled with the previous value.

Labels keep a position relative to each track, move around nearby players and reset at shot boundaries. An asterisk and corner marks flag a display-only box in a short gap. Those boxes never enter the raw tracks, shirt reader, movement estimates or coverage totals. A redraw can update presentation on an old job. Run a new analysis to apply tracking changes and retain the earlier job for comparison.

When players overlap, a neutral label such as `T7 / T24 ?` shows the possible IDs. The group outline can span two boxes while the players separate. Individual measurements and shirt numbers stay hidden on that outline. In the raw frame's `shared_boxes`, a `withheld` entry has no assigned track. Other entries can still support tracking, but new movement reports exclude those positions before fitting speed or accumulating distance. A `reconnected` observation resumes an earlier ID after a longer gap without filling in the missing positions.

With appearance matching enabled, the Lab can run the same detector on a closer view of a disputed pair. Two distinct detections must match both players' appearance, kit and position in adjacent frames. The split can recover missing observations for existing IDs. It works with jersey recognition off. Speed and distance still skip the overlap because the feet may be occluded.

In `raw/frames.jsonl`, the full-frame `detections` stay unchanged. A track with `association: "contact"` stores the local detection's box in original frame coordinates and its score directly. Its `detection_index` is null because it came from another detector pass. Each `contact_splits` entry records the crop window, pair, previous assignments and original shared boxes. The manifest counts detector windows, retries, confirmed pairs and added observations. A confirmed pair can refine two existing boxes without increasing the observation count.

For an already confirmed pair, a short upper-body detection can trigger a final check on a horizontally flipped crop. The Lab maps the new detection back to the source frame before checking its position, colour and appearance. The `mirror` field in `contact_splits` identifies the retried track, crop window, original partial box, detector score for that partial box and the fraction covered by the new detection. The accepted detection's score is on the track. Use `--contact 722 724 8 1 19` in the comparison below to review the three frames around the late occlusion in the development clip.

Overview counts otherwise usable observations excluded for uncertain identity. In `tracks.csv` those rows have reason `identity_uncertain` and blank pitch and movement fields. Camera and calibration failures retain their original reason. Previous saved reports stay unchanged. See [tracking limitations](LIMITATIONS.md) for the conditions.

### Checking referee and player labels

New analyses resolve a single role for each track before assigning teams or computing movement. With appearance matching enabled, a recent, isolated track can keep its ID through a conflicting referee or player detection. The predicted position, shirt colour and appearance must agree. A weak detection can only continue a recent observation under tighter spatial limits. It cannot vote for a referee role.

Open **Raw inference** and expand **Track role** for a disputed track. The row shows the role used for the overlay and analytics. An amber frame label shows a conflicting detector classification. The expanded row gives the primary detection counts and any supporting official tracks. The API exposes `frame_class`, `track_class`, `primary_votes`, `role_reason` and `supporting_official_tracks` in the raw frame response. Older analyses still show their saved labels.

The Lab excludes officials from the player table, movement estimates and jersey reader. Check the underlying detections and the video on both sides of a gap. Several track IDs can still represent one official. The [role checks](LIMITATIONS.md) never insert a missing position or stitch IDs across an absence. To apply them to old footage, run a fresh analysis and keep the earlier copy for [comparison](#comparing-tracking-runs).

### Individual speed and distance

In **Player review**, compare measured time with time in view. The clip percentage uses measured time divided by the full clip duration. Average speed uses only the distance and time counted for that track. When a player disappears or their feet are hidden, the chart breaks. Accumulated distance resumes from the last measured total without charging for the gap.

New reports record `robust_spline_v1` in `movement_limits.estimator` and the manifest's movement stage. Each uninterrupted sequence of trusted pitch positions gets its own cubic smoothing spline. Two rounds of weighting reduce the influence of brief position errors. Speed comes from the slope of the fitted path. Distance follows that path through the observation times, including turns within each half-second interval. The interval still determines whether to count movement, stationary time, or neither. The default speed check requires at least five samples spanning 0.9 s in a 1 s window. The original projected coordinates remain available in `tracks.csv`.

For a like-for-like comparison, use a separate copy of the same saved tracks and calibration. Check the raw file hashes, timestamps, run boundaries and availability of each reading before comparing speeds or distances. A smoother trace can still be wrong. The movement tests cover known paths, including a curved run, irregular timestamps, partial observations and noisy boxes.

### Checking pitch alignment and foot positions

In **Overview**, open a completed analysis with current, calibrated movement measurements and choose **Refine pitch and feet**. The Lab creates an experimental copy with its own report and annotated video. Use **Show source analysis** and **Show refined copy** to switch between them. The source recording must still be available. The Lab checks its hash and the saved inputs, then reuses the timestamps, camera motion, detections, track IDs, teams and any saved jersey results. No models run.

The copy uses two checks.

1. In the frames where you marked the pitch, the Lab looks for two intersecting painted lines near each landmark. It needs at least six inliers and two supported adjustments in a shot. It keeps the original fit unless the new fit preserves the inliers, improves the mean pitch residual and passes the consistency and leave-one-out checks. This changes the mapping from the shot to the pitch. It leaves the frame-to-frame camera motion alone.
2. Where a lower leg stands out against the turf, the Lab averages the visible boot edge with the bottom of the box. The horizontal position stays at the centre of the box. Crowding, weak contrast or an image boundary prevent this correction. Disputed identities and hidden feet still have no movement reading.

For a local API client, send `POST /api/jobs/{job_id}/refine-geometry` on the source analysis and follow the returned job. The copy records its source and processing time in `manifest.json`. The report counts adjusted landmarks and accepted boot observations. Inspect `raw/geometry.json` for candidate positions and `tracks.csv` for the actual `foot_x_px`, `foot_y_px` and `foot_source` used for projection. An empty source means no accepted foot position. Start from the source analysis for another comparison.

Check a few line intersections in frames you did not mark, including the ends of a camera pan. Compare visible boot edges separately. Keep the same measured intervals when comparing speeds and distances. A better fit at the marked points alone cannot establish physical accuracy.

### Checking camera drift during pans

Open the analysis you want to keep in **Overview** and choose **Correct camera drift**. To keep the boot estimates from **Refine pitch and feet**, start from that copy. The Lab queues a new analysis and rendered video with the same tracks, jersey settings and overlay layers. Switch back with **Show source analysis**. The equivalent local request is `POST /api/jobs/{job_id}/correct-pan`.

The Lab checks the paint roughly four times per second in calibrated shots with at least six inliers and a consistent fit. It masks people and detections, measures offsets perpendicular to the projected stripes, then fits a small correction to the pitch projection. The fit penalises changes that would move ground positions substantially. This matters on the far side of the pitch where a small pixel error can move a player a long way. Separate areas of the image are reserved to check the fit.

The Lab smooths accepted adjustments over time and interpolates only within supported stretches. It keeps the original mapping elsewhere. The pitch overlay, calibration preview and movement calculations use the correction. The saved camera registration, boxes, tracking, foot pixels and clicked calibration points remain available unchanged. A changed pitch fit disables that shot's adjustment.

The `pan` section of the report lists sampled and corrected frames, accepted checks and any shots skipped after recalibration. The line mismatch is the average absolute offset perpendicular to the paint in the check areas, capped at three pixels per sample and averaged equally across accepted frames. These checks help select corrections. For a separate comparison, inspect other frames and measure the same fixed intersection repeatedly as it crosses the screen. Check both alignment in pixels and the apparent movement of that fixed point on the pitch. Compare players only over matching measured intervals.

The copy stores the per-frame adjustments and check scores in `raw/pan.json`. The manifest records its source and the inputs it reused. Run `python -m unittest discover -s tests -p test_pan.py` from `lab` to test a known pan, missing markings, interruptions and recalibration without model inference.

### Checking the far touchline

Open a **Camera drift** copy with supported adjustments. Choose **Refine far touchline** in **Overview**. The Lab makes a new analysis and annotated video from the saved tracks, boots, camera estimates and jersey settings. Choose **Show source analysis** to compare them. A local client can use `POST /api/jobs/{job_id}/refine-touchline`.

The Lab looks for paint on the distant sideline in the frames used for camera drift correction. It masks detections and tracks, groups the remaining pixels into strips and fits a shallow curve to the vertical offsets. It reserves one strip in three to check agreement. Adjacent frames must give consistent evidence. Missing support, camera gaps and shot boundaries break the adjustment.

The curve adjusts the pitch overlay vertically by at most five pixels. The effect tapers to zero at a line 12 m infield. Movement calculations apply the inverse adjustment to measured pixels before projecting them onto the pitch. The video, tracked boxes, original foot pixels and midfield mapping stay unchanged. Speeds near the boundary of the adjusted area can also depend on neighbouring positions through the existing smoothing step.

Check `pan.touchline` in the report for coverage and mean absolute vertical mismatch on the reserved strips. This score caps errors at three pixels and helps select adjustments. For a separate check, inspect other frames at the halfway-line crossing and several positions along the touchline. Check apparent movement of the same landmark across frames as well as its alignment. The local copy stores parameters and strip checks in `raw/touchline.json`. Run `python -m unittest discover -s tests -p test_touchline.py` from `lab` for synthetic checks of the correction and its inverse.

### Comparing tracking runs

To compare two local analyses, run `python compare_tracking.py OLD_OUT NEW_OUT` from `lab` with the two jobs' `out` directories. The script checks the recording, frame alignment and saved detections before counting gaps and jumps for all tracked people, including officials. It also checks ID changes between consecutive detections with confidence ≥0.40 in the same shot. Each link between detections and each match to both runs must have box intersection over union ≥0.50 with no alternative above 0.30 in either direction. This proxy misses many crowded crossings. Inspect the players before and after an overlap to check who kept each ID.

Read `id_changes` alongside `changes_including_short_gaps`. The latter includes links spanning one or two intermediate frames where either run lacked a match. Every intermediate detector link must remain unambiguous, and both runs must match at both endpoints. This helps reveal handoffs hidden by a brief abstention. Neither count establishes identity accuracy without labelled video.

The `change_audit` also checks each run's own links, including short gaps. For each detected ID change, it checks the same two endpoints in the other run. `other_changed` and `other_stable` count comparable outcomes. `other_unmatched` means at least one endpoint was unavailable, so the change remains unresolved. `shared_endpoint` counts changes involving an explicitly ambiguous box in that run. Review the source before and after separation, since an isolated detector box can contain several people.

Adding a second player can make an originally isolated link ineligible for comparison. Use `--contact START END ID1 ID2 ...` to check the same inclusive frame interval in both copies. Confirm that the IDs refer to the same people in both runs. `all_present` counts frames with the selected IDs, while `all_separate` also requires distinct boxes and no unresolved group for those IDs. Neither count proves correct identity. For the three-player development crossing, run `python compare_tracking.py OLD_OUT NEW_OUT --contact 716 720 8 1 19` and inspect the footage around those frames.

For footage with bright lime and white kits, add `--lime-white-source ORIGINAL_VIDEO` to the comparison command. It checks the source hash and counts outfield tracks with evidence of both colours in separate windows. Each colour must appear in at least 80% of a nominal second. It also counts detections showing the minority colour on tracks with at least one nominal second of classifiable observations and at least 80% agreement on the main colour. This exploratory check uses bright torso pixels, can be confused by lighting and occlusion, and misses switches between teammates. It writes no images and does not affect tracking.

The `switch_review` section lists each run's raw flags from `change_audit`, including the frame range, track IDs and original detection indices. A box can move from one player to another through a merged detection even when the tracker follows both correctly. With the verified lime/white source, the review marks a **likely detector crossover** only when every intervening box is a documented merge of the same pair, both players remain separately observed, their different kit colours stay consistent and forward and reverse optical flow support both IDs. It checks one extra frame on either side. Direct changes, missing evidence, ambiguous colours and uncertain motion stay open. All original counts are preserved.

Check `needs_review` in each run. It includes both `remaining_flags` and separate `kit_exchange_alerts` for two players swapping apparent colours across a contact. A reciprocal exchange can escape the box comparison entirely. Without a source video all raw flags stay open and kit alerts are unavailable. These are review aids for this kit combination. They cannot verify a player's identity or establish a switch rate.

### Comparing different match recordings

Run `python compare_matches.py FIRST_OUT SECOND_OUT` from `lab` with two completed jobs' `out` directories. Use current calibrated copies with the same processing steps and both jersey options off. Confirm match identity from the source records. Different file hashes alone cannot distinguish two matches from two encodes of the same play.

The command reads saved files, verifies checksums and compares model fingerprints, association settings, pitch dimensions and processing options. It prints aggregate JSON. Each recording keeps its own frame rate and track IDs. For a worked example, see the [Ajax v Utrecht movement check](FOOTAGE.md#ajax-v-utrecht-movement-check).

- **Tracking** counts all tracked people. A gap means a track disappeared and returned within a shot. ID flags use isolated links between adjacent frames in the same shot, with the overlap and confidence rules above. Rates use 1,000 observations for gaps and 1,000 eligible links for flags. A change between a player and an official can split one person across two roles. Check the video for both this failure and contacts that the link test misses.
- **Camera** reports usable frames, landmark fit, pitch coverage and supported adjustments. A tight fit over a small area gives little evidence about projection farther away.
- **Movement** reports the fraction of player and goalkeeper observations with each metric. Pooled speed uses total observed distance divided by measured player-time, converted to km/h. Metres per measured player-minute use the same denominator. A missing denominator gives `null`. Different play, visibility and tracking errors all affect these values.

### Interface examples

These screenshots show the seven-section Lab at [Phase 6](https://github.com/crestadev/foulpraisal-research/commit/8f584a3). The 180-frame synthetic clip supplies positions, detections and IDs. Tracking, appearance matching and shirt reading were off. The figures illustrate the interface. Open any image for the full-size view.

| [Overview and Analysis](#reading-the-overlay) | [Pitch Calibration](#checking-pitch-alignment-and-foot-positions) |
|---|---|
| ![Annotated demo with track labels, visible measurements and options to refine the camera geometry.](docs/screenshots/phase-6/overview.png) | ![Six known landmarks and projected pitch markings on a generated frame.](docs/screenshots/phase-6/pitch-calibration.png) |
| **[Tactical Analysis](#workflow)** | **[Player review](#individual-speed-and-distance)** |
| ![Paths of eight scripted tracks on the calibrated pitch.](docs/screenshots/phase-6/tactical-analysis.png) | ![Track 1 in the video and on the pitch with the time cursor on the cumulative distance curve.](docs/screenshots/phase-6/player-review.png) |
| **[Match Analytics](#individual-speed-and-distance)** | **[Research Lab · Raw inference](#checking-referee-and-player-labels)** |
| ![Speed, distance, measurement coverage and unknown ball control.](docs/screenshots/phase-6/match-analytics.png) | ![Frame inspector with track roles, team assignments and projection status.](docs/screenshots/phase-6/track-roles.png) |

**Foul recognition** has three entry points. The screenshots below show the setup screens with the local V7c files available. No match was scanned and no assessment was produced for this walkthrough.

| [Scan a recording](#full-match-scan) | [Review one incident](#foul-recognition) | [Evaluate unseen matches](#independent-evaluation) |
|---|---|---|
| ![Choose a recording for a full-match scan.](docs/screenshots/phase-6/match-scan.png) | ![Add one to four camera angles for the same incident.](docs/screenshots/phase-6/incident-review.png) | ![Choose unseen recordings and register blinded event annotations.](docs/screenshots/phase-6/independent-evaluation.png) |

[Earlier interface screenshots](baseline/results/screenshots/) · [Phase 6 engineering checks](#phase-6-verification) · [Evaluation protocol](EVALUATION.md)

## Requirements

- Windows or Linux, Python 3.12, Node.js and npm for the frontend build. An NVIDIA GPU is recommended for model inference. CPU execution is slower.
- Match analysis uses the detector, ReID model and ByteTrack components from the **read-only original application**. Point `FOULPRAISAL_ORIGINAL_AI` at its `ai` directory. The Lab applies its own association rules in [tracking.py](service/pipeline/tracking.py). The original application remains unchanged.
- To explore the generated demo without private weights, leave `FOULPRAISAL_ORIGINAL_AI` unset. Create a synthetic clip, select **Calibrate pitch**, fill in the known points, save and analyse with shirt reading off. Positions and track IDs come from the generator. The Lab still computes camera registration, calibrated movement, charts and exports. This path provides no evidence about detector or tracker performance.
- **Private checkpoints** (never committed):

  | File | Location |
  |---|---|
  | Detector `yolo_detection/best.pt` | `<original>/ai/using_models/` |
  | Fine-tuned OSNet `reid/osnet_x0_25_soccernet.pth` | `<original>/ai/using_models/` |
  | Historical `jersey/jersey_efficientnet_b0.pth` | `<original>/ai/using_models/` |
  | Four V7c heads `seed_{42,123,3407,7}_best.pt` | `<original>/ai/using_models/foul/ensemble/` |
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

After building the frontend, return to the repository root. For the [generated demo](#try-the-demo), run `lab\start.cmd` in Command Prompt or `.\lab\start.cmd` in PowerShell. The startup warning about missing original models applies to uploaded footage. Open <http://127.0.0.1:8765/>.

For real footage with the required local files, set `FOULPRAISAL_ORIGINAL_AI` to the original application's `ai` folder before starting.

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

To keep the source analysis intact, run `python recalibrate_copy.py ANALYSIS_ID CALIBRATIONS.json` from `lab` before starting the service. Supply a JSON object keyed by the saved shot IDs, as in a job's `calibrations.json`. Each shot can include a `frame_indices` entry for each landmark. The command checks recording permission, the recording hash and the saved input checksums. It creates a separate analysis using the saved tracks, camera positions and any shirt readings. No model runs. Open the new analysis using `/?analysis=NEW_ID` and draw its annotated video from Overview. The original analysis and its video remain available.

## Workflow

1. **Upload** a video and confirm you are allowed to process it. *Create a synthetic demonstration clip* gives a generated scene with known trajectories; its detections are scripted and labelled as not a model.
2. **Calibrate the pitch** (recommended). Choose a frame with clear pitch lines, click a landmark on the pitch diagram and then the same landmark in the video. Four points are the minimum; six or more, spread over the visible pitch, make the result checkable. Without a calibration the analysis still tracks players but reports no distance or speed.
3. **Analyse.** The synthetic demo works without private model files. For uploaded footage, check the available models and settings before starting.
4. **Review a player.** Click a player in the Match Analytics table, a dot in Tactical Analysis or a box in Player review. Step through the video or use the chart to inspect a frame. Switch between speed and cumulative distance. The chart loads up to 600 frames at a time.
5. **Check the measurements.** *In view* counts the duration of frames containing the track. *Measured time* counts valid intervals between observations. Select a gap to see why a value is missing. Older jobs may lack detailed reasons or visibility data.
6. **Record corrections** by assigning a team and player code to a frame range. You can undo assignments and download the review history as JSON. These annotations appear in Player review. Original track IDs and aggregate statistics stay unchanged.
7. **Download results** from Overview. Use `tracks.csv` to check the per-frame values. Outdated exports stay disabled until refreshed.

After analysis you can select landmarks across several registered frames of the same camera shot. Each point retains its source frame. Check the pitch lines and highlighted region before saving. Recalibration recomputes statistics from saved tracks without rerunning detection. The annotated video is marked stale and redrawn on demand.

## Foul recognition

Open **Foul recognition** in the sidebar, **Review a foul incident** on Overview, or use the incident link at the current frame in Player review. No player detector, jersey reader, match analysis or calibration is needed.

1. **Check the model.** The Lab verifies the original `foul/src/model_v7.py` and all four private seeds against the [replay loader](../scripts/replay_validation.py) and [recovery inventory](../docs/recovery.json). It also expects the [official R(2+1)D-18 Kinetics-400 weights](https://download.pytorch.org/models/r2plus1d_18-91a641e6.pth) in the Torch Hub checkpoints cache. The service never downloads weights or falls back to a smaller ensemble. To populate the public backbone cache once, run the following in the Lab Python environment.

   ```sh
   python -c "from torchvision.models.video import R2Plus1D_18_Weights as W; W.KINETICS400_V1.get_state_dict(progress=True, check_hash=True)"
   ```

2. **Choose the incident.** Pick one to four distinct camera clips from the library or upload authorised footage. Scrub each view and set its first and last frame, both inclusive and zero-based. Each window must contain 16–900 frames. This is a service limit. The four-second shortcut uses nominal FPS and clips to the video bounds. Confirm that the selected views show the same incident.
3. **Score and inspect.** Each view contributes 16 uniformly sampled RGB frames resized to 224 × 224 and normalised using the recovered V7 preprocessing. The frozen backbone produces 512 features per view. The four attention heads receive float32 inputs and a mask for real views. A mean sigmoid score of at least 0.50 gives a foul suggestion. The vote count describes disagreement and does not decide the label. A failed view prevents a decision. The built-in synthetic demo can be run alone as a pipeline check with the real weights. Its decision is always withheld.
4. **Review the record.** Open each camera's sample grid and inspect the full-precision scores in the JSON download. The local record includes clip hashes, frame indices, model hashes, device and processing time excluding queue wait. Keep footage and derived files private. Deleting any source removes dependent reviews. Other camera files remain in the library.

### Incident API

Use the existing authorised `POST /api/videos` upload for each clip. Check `GET /api/models` under `foul`. Submit `POST /api/incidents` with the returned video IDs. The following example uses placeholders.

```json
{
  "title": "Penalty area challenge",
  "same_incident": true,
  "views": [
    {"video_id": "000000000001", "start": 0, "end": 99},
    {"video_id": "000000000002", "start": 25, "end": 124}
  ]
}
```

Poll `GET /api/jobs/{id}` after the 202 response. Standard job cancellation and retry apply. Successful jobs expose `GET /api/incidents/{id}` (add `?download=true` for an attachment) and `GET /api/incidents/{id}/samples/{index}` for each zero-based view. The API accepts local video IDs only and fixes the decision threshold.

## Full-match scan

1. Open **Scan match for fouls** on Overview or choose **Foul recognition → Full-match scan**. Check the [same frozen models](#foul-recognition) used for incident review.
2. Select one recording from the library or confirm permission and choose **Upload match**. The upload streams to local storage. The default match limit is 8,192 MiB. Set `FOULPRAISAL_MAX_MATCH_MB` to change it. If only `FOULPRAISAL_MAX_UPLOAD_MB` is configured, it applies to both upload routes.
3. Choose **Scan full recording**. You can leave the page, return through history, cancel a job or retry it from the beginning. Results become available after the whole job succeeds.
4. Check the coverage and timeline. Browse candidates by score or recording time, or choose **Every window** to inspect rejected moments. Each preview includes up to two seconds of context on each side. **Review incident and add angles** opens the scored frame range without the extra context. Align any additional angles manually.
5. Download the ranked candidates or all windows as CSV. The JSON also includes sampled frame indices, model and source hashes, decision settings, gaps and skipped ranges. Deleting the source removes its local scans and dependent incident reviews.

### How moments are selected

The scanner reads frame timestamps, splits at gaps over 0.5 seconds and places three-second windows every 1.5 seconds. A final window covers the end of each usable span. Each scored window supplies 16 sampled frames to the frozen backbone and four V7c heads. Overlapping windows reuse decoded samples. Coverage counts source frames inside scored windows. Short regions with fewer than 16 usable frames can go unscored.

The mean head score must reach 0.50 and exceed the local median by at least 0.10. The median uses at least two other windows in the same continuous span, each disjoint from the current window and centred within 15 seconds. The strongest score within three seconds wins, with ties going to the earlier window. In descending score order, a retained peak suppresses others within six seconds in that span. The built-in synthetic demo withholds all candidates.

**These are experimental review rules.** Times mark window centres relative to the first video frame. A candidate needs human review and an empty list can miss fouls. See [limitations](LIMITATIONS.md#foul-recognition).

### Local scan API

| Request | Purpose |
|---|---|
| `PUT /api/videos/match` | Stream raw video bytes with `X-Authorised: true` and the percent-encoded filename in `X-Video-Name`, or reuse an existing authorised video ID |
| `POST /api/scans` | Submit `{"video_id":"<library ID>"}` with an optional `title` |
| `GET /api/jobs/{id}` | Poll progress. Use the standard job cancel and retry endpoints |
| `GET /api/scans/{id}` | Read the complete result or add `?download=true` to save it |
| `GET /api/scans/{id}/export/{table}` | Download `candidates` or `windows` as CSV |
| `GET /api/scans/{id}/windows/{index}/preview` | Play a short silent MP4 for a zero-based window index |

## Independent evaluation

Open **Foul recognition → Independent evaluation** to upload authorised, previously unseen regulation matches. Download the private cohort template, complete it with independently audited match identities and blinded event labels, then load the file and choose **Lock cohort and evaluate**. A recording submitted to a scan or incident review first is ineligible.

The [evaluation guide](EVALUATION.md) describes the frozen event definition, matching, uncertainty, private exports and offline verification. **No independent full-match performance estimate is available yet.** The previous validation replay and the generated fixtures cannot establish event detection accuracy.

## Tests

### Phase 6 verification

The tracking and role update at [`bf38690`](https://github.com/crestadev/foulpraisal-research/commit/bf386905ca4e647e201dfd61ab278515dde3f65e) passed 279 Lab tests, 67 frontend tests and two repository safety checks. The frontend production build succeeded.

| Working directory | Check |
|---|---|
| Repository root | `python -B -m unittest discover -s lab/tests` |
| Repository root | `python -B -m unittest discover -s tests -p test_repository_safety.py` |
| `lab/frontend` | `npm test` and `npm run build` |

Two local recordings were processed with jersey recognition off. For each recording, the comparison checked the detector outputs, camera registration and calibration against the retained analysis. Both updated annotations decoded end to end. The [licensed recording comparison](FOOTAGE.md#referee-follow-up-on-the-same-segment) reports the role changes and remaining overlap flag. Validation of identity and physical movement on independent matches remains open.

### Phase 5 verification

From the repository root, `python -B -m unittest discover -s lab/tests` passed 167 tests and `python -B -m unittest discover -s tests` passed 68. In `lab/frontend`, `npm test` passed 52 tests and `npm run build` succeeded. The [evaluation guide](EVALUATION.md#engineering-checks) distinguishes these checks from independent evaluation.

### Phase 4 verification

From the repository root, `python -B -m unittest discover -s lab/tests` passed 148 tests and `python -B -m unittest discover -s tests` passed 68. In `lab/frontend`, `npm test` passed 44 tests and `npm run build` succeeded.

The optional `python -B lab/verify_match_scan.py` check generated 90 minutes of 64 × 48 MJPEG at 25 fps in temporary storage. The frozen models ran on CUDA. All 135,000 frames fell within the 3,599 scored and exported windows, each with four head scores. The worker measured 209.87 seconds from source verification through CSV export, excluding video generation, queue wait and final JSON writing. The generated scene checks duration handling only. Broadcast speed and event accuracy remain unknown.

A browser check on a shorter generated recording covered scan completion, preview playback, opening the selected frames in incident review and returning to the same window and sort order. The upload API and frontend upload logic were tested separately. The native file picker was not exercised.

### Phase 3 verification

Using the commands below with local model files available, 134 Lab tests, 68 repository tests and 35 frontend tests passed. The frontend production build succeeded. Tests that need the original model files can be skipped on machines without those assets.

On generated features the four V7c head scores matched the replay code for one, two, three and four views. A two-view job processed generated video through the actual backbone and four heads. Browser checks covered trimming clips from the library, switching sample grids, restoring history and withholding the built-in demo decision. The browser file picker was not verified. The upload API and frontend upload logic were tested separately. These checks provide no new evidence about match accuracy.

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

Synthetic results against the original implementation are in `baseline/results/`. They cover calibration and movement before and after, jersey inference parity (bit-identical on all ten checkpoints), and an integrated synthetic run. The [licensed recording check](FOOTAGE.md#ajax-v-utrecht-movement-check) covers tracking, calibration and movement with jersey recognition disabled. A broader real-footage evaluation remains pending.

## Limitations

The full list is in [LIMITATIONS.md](LIMITATIONS.md) and the footage record in [FOOTAGE.md](FOOTAGE.md). In short:

- **Footage.** Synthetic scenes have known truth. The licensed match clip has no reference trajectories or labelled identities. Earlier local diagnostics on two private clips remain unpublished.
- **Calibration coverage.** Marking one penalty area covers about 5% of the pitch. Most players may then be outside the trusted area. Mark spread-out landmarks on several frames of the same shot. A low residual indicates consistency but cannot establish physical accuracy or detect every incorrect pairing.
- **Camera compensation.** Each frame is registered to its shot by a homography, with measured uncertainty. Heavy motion blur, strong zoom, replays and cuts can end a shot, and a new shot needs its own calibration. The Lab withholds measurements when the camera position is unknown. Registration has not been checked against ground truth on real footage.
- **Jersey generalisation.** The [historical reader](../experiments/jersey-independent-001/results.md) missed its requirements on two independent matches. The [three development refits](../experiments/jersey-colour-001/results.md) still await independent validation. Suggestions never replace a tracker ID.
- **Foul review.** Scores depend on the selected views and timing. A candidate requires human review. An empty timeline can miss incidents. The [full-match evaluation](EVALUATION.md) still needs authorised, independently labelled matches.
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
- The original application clips still lack documented permissions. Openly licensed sources are recorded separately in [FOOTAGE.md](FOOTAGE.md).

Footage, survey data, model weights and credentials are never part of the repository. `tests/test_repository_safety.py` enforces this.

