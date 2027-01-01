# Foulpraisal Research

Foulpraisal studies how reliably computer vision can follow players, measure movement and flag possible fouls in football broadcasts. The local Research Lab brings five research streams into one interface.

The [standalone jersey study](https://github.com/crestadev/foulpraisal-jersey-study) scored the same 141 player tracks with and without training examples from their match. On the 110 tracks whose numbers appeared in every training set, the digit readers were **64.09–77.73 percentage points more accurate** when the match was familiar.

[Revision 5 manuscript (PDF)](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/paper/jersey-recognition-r5.pdf) · [Supplement (PDF)](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/paper/supplement/jersey-supplement-r5.pdf) · [Three-seed results](#three-seed-results) · [Reproduce the study](https://github.com/crestadev/foulpraisal-jersey-study#reproduce-the-results)

**Phase 6 is on `main`.** The Lab can analyse player movement, scan a recording for possible fouls and review a play from up to four angles. Independent full-match spotting results and reference measurements of real player speed and distance are still pending.

[Run the Lab](#research-lab) · [See all nine screenshots](lab/README.md#interface-examples) · [Explore the studies](#research-portfolio) · [Manuscripts](#manuscript) · [Reproducibility](#reproducibility)

| Tactical Analysis | Player review |
|---|---|
| ![Eight scripted players and their paths on the calibrated pitch.](lab/docs/screenshots/phase-6/tactical-analysis.png) | ![The selected player in the video and on the pitch, with cumulative distance at the selected frame.](lab/docs/screenshots/phase-6/player-review.png) |

*The Lab's generated demo supplies positions and track IDs. Select a player on the pitch to inspect the measurements behind a point on their path. [Try the same workflow](lab/README.md#try-the-demo).*

## Contents

- **Use the Lab** · [Getting started](#research-lab) · [Phase 6 changes](#tracking-and-player-movement) · [Referee check](#referee-tracking-check) · [Foul review and evaluation](#full-match-foul-spotting)
- **Explore the evidence** · [Jersey numbers](#jersey-number-recognition) · [Detection](#object-detection) · [Tracking](#multi-object-tracking) · [Re-identification](#player-re-identification) · [Foul recognition](#multi-view-foul-recognition)
- **Assess the project** · [Compute costs](#computational-efficiency) · [Limitations](#limitations) · [Next steps](#next-steps) · [Manuscripts](#manuscript) · [Reproducibility](#reproducibility)

## Research Lab

The [Lab](lab/README.md) runs a FastAPI service and a React interface on one machine. The public checkout includes the application, tests, protocols and aggregate results. Model weights and match footage stay outside Git.

1. **Start locally.** Follow the [requirements](lab/README.md#requirements) and [installation guide](lab/README.md#install), then return to the repository root. On Windows, run `.\lab\start.cmd` and open [localhost on port 8765](http://127.0.0.1:8765/). See [Start](lab/README.md#start) for other systems.
2. **Try the demo without private models.** Leave `FOULPRAISAL_ORIGINAL_AI` unset. Generate a clip, fill in its known pitch landmarks and analyse with scripted positions and shirt reading off. Open Match Analytics to compare the teams or inspect one track.
3. **Use your own recording.** Confirm [permission](lab/FOOTAGE.md) and configure the [required local files](lab/README.md#requirements). Calibrate each camera shot for measurements in metres. Foul review runs independently of tracking and calibration. Reserve evaluation matches before any interactive scoring.

<details>
<summary>How video, models and saved records fit together</summary>

```mermaid
flowchart TD
    V["Football recording"] --> D["YOLO26s detections"]
    D --> T["ByteTrack and OSNet<br/>track association and role checks"]
    T --> J["Optional shirt suggestions"]
    T --> P["Player positions on the pitch"]
    V --> C["Camera registration<br/>and pitch landmarks"]
    C --> P
    P --> A["Speed, distance and tactical views"]
    D --> B["Ball observations"]
    B --> A
    V --> S["Single-view match scan"]
    S --> I["Review an incident<br/>with 1–4 views"]
    X["Selected camera clips"] --> I
    I --> F["V7c ensemble score"]
    H["Reserved unseen matches"] --> E["Frozen scan and event matching"]
    L["Blinded annotations"] --> E
    E --> R["Full-match evaluation report"]
```

The Lab saves raw observations, calibration and analysis records separately. Reviewers can compare a revised projection with its source analysis without repeating detection. The [Lab architecture](lab/README.md#architecture) includes the local queue, data flow and export paths.

</details>

### Tracking and player movement

Phase 6 separates what a viewer sees on screen from what counts as an observation. A smooth label can help someone follow the play even when the camera briefly loses the player. That interval contributes no measured distance.

| When reviewing a recording | What to check |
|---|---|
| [Annotated playback](lab/README.md#reading-the-overlay) | Labels stay relative to each track. An asterisk marks a display-only box across a short gap. Missing speed or distance stays blank. A measured zero remains visible. |
| [Crowded encounters](lab/README.md#comparing-tracking-runs) | The tracker can recheck a close crop against position, appearance and kit colour. Unresolved overlaps show the possible IDs together. Their uncertain positions are excluded from individual measurements. |
| [Players and officials](lab/README.md#checking-referee-and-player-labels) | The Lab resolves roles across frames before assigning teams. Raw inference keeps the detector label alongside the final role. Officials are excluded from player totals. |
| [Shirt suggestions](lab/README.md#shirt-numbers-and-track-labels) | Turn reading off or inspect supporting crops. `T` identifies a track and `~` marks an unverified number. A suggestion never replaces a track ID. |
| [Feet and pitch lines](lab/README.md#checking-pitch-alignment-and-foot-positions) | Compare a separate copy with refined landmarks and visible boot positions. Inspect [drift during pans](lab/README.md#checking-camera-drift-during-pans) and [far touchline alignment](lab/README.md#checking-the-far-touchline) where there is enough visible paint. |

**Read measured time alongside distance.** The Lab fits a separate smooth path to each uninterrupted sequence of trusted pitch positions. Speed follows the slope of the path. Distance accumulates along its turns and pauses at gaps. A player with less usable footage can have a smaller total even if they ran farther. [Measurement rules](lab/README.md#individual-speed-and-distance) · [Compare different recordings](lab/README.md#comparing-different-match-recordings)

### Referee tracking check

The comparison used the same 14 seconds of [Ajax v Utrecht by FCUFAN](lab/FOOTAGE.md#ajax-v-utrecht-movement-check) ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). Both runs used identical full-frame detections, camera registration and pitch calibration with jersey recognition off.

![Gaps fell from 62 to 43. Across 8,458 shared links, ID change flags fell from six to one, including a fall from five to zero involving officials.](docs/figures/phase-6-tracking.svg)

The central referee kept one ID over 408 observed frames. The player table stopped counting 4.02 m previously assigned to an official. The remaining flag involved overlapping players whose earlier IDs returned after separation. The assistant referee still had five IDs across gaps.

**These are development diagnostics.** A flag identifies a transition worth reviewing. Verifying an identity switch requires labelled identities. The number of player observations also changed. Speed coverage rose from 77.0% to 79.5% even though the number of measured observations fell from 7,016 to 6,993. [Counts, denominators and limitations](lab/FOOTAGE.md#referee-follow-up-on-the-same-segment)

### Full-match foul spotting

| [Scan a recording](lab/README.md#full-match-scan) | [Review one play](lab/README.md#foul-recognition) |
|---|---|
| ![Full-match scan setup with local V7c model availability and recording selection.](lab/docs/screenshots/phase-6/match-scan.png) | ![Incident review setup for adding camera angles of one play.](lab/docs/screenshots/phase-6/incident-review.png) |
| The scanner scores three-second windows every 1.5 seconds. It ranks local peaks for human review. | Align one to four views of the same incident. Inspect the sampled frames, head scores and ensemble decision. |

The [selection rule](lab/README.md#how-moments-are-selected) can miss events or flag replays. An empty timeline cannot rule out fouls. The model does not identify an offender or recommend a sanction.

**Independent evaluation is implemented and awaiting data.** The [evaluator](lab/EVALUATION.md) locks unseen matches and blinded annotations before scanning. It pairs alerts and reference events one to one within ±3 seconds, then reports precision, recall, F1, false alerts per hour and uncertainty across matches. The [411-incident replay](#multi-view-foul-recognition) starts with selected plays and cannot measure missed events across a broadcast.

## Research portfolio

Each study answers a different question. The evaluation unit matters when interpreting a score.

| Stream | Evidence available | What the result covers |
|---|---|---|
| [Jersey numbers](#jersey-number-recognition) | Two digit readers, three seeds and three development matches. | On 950 known tracks, stronger colour augmentation improved the first guess but reduced correct numbers issued from 5.54% to 3.05%. |
| [Object detection](#object-detection) | YOLO26s validation replay on 38 images and 905 boxes. | Four-class mAP50–95 of 0.599. Source matches remain unverified. |
| [Multi-object tracking](#multi-object-tracking) | Motion-only ByteTrack control on 57 sequences. | Association with ground-truth boxes. IDF1 reached 78.905%. |
| [Player re-identification](#player-re-identification) | OSNet training and split audit. | All three source games occur in both training and validation. |
| [Multi-view foul recognition](#multi-view-foul-recognition) | Four frozen V7c heads replayed on 411 incidents. | Balanced accuracy of 66.94% on selected validation clips. |

## Jersey number recognition

**Can a shirt reader recognise numbers in a match it has never seen?** A tracklet is a sequence of crops of one player. The readers sample frames, score each crop with EfficientNet-B0 and average the probabilities into one decision.

![Frame sampling, EfficientNet-B0 and either a whole-number or digit head produce one tracklet decision.](docs/figures/jersey-reader.svg)

### Three-seed results

We repeated the [planned comparison](experiments/jersey-seeds-001/plan.md) of the two digit readers at seeds 42, 43 and 44. Each time, the readers trained on two matches and scored the third, rotating through games 4, 6 and 9.

**Stronger colour augmentation improved the first guess but produced fewer correct numbers after confidence filtering.** This happened at all three seeds with the same thresholds.

| Outcome | Standard digits | Stronger colour | Always unreadable |
|---|---:|---:|---:|
| Correct first choice on 950 known tracks | 18.14% | 20.88% | — |
| Any number issued on 950 known tracks | 7.51% | 4.18% | 0% |
| Correct number issued on 950 known tracks | 5.54% | 3.05% | 0% |
| Exact answer on all 1,224 tracks | 19.44% | 18.36% | 22.39% |

The two trained readers’ scores are three-seed means. The post-hoc rule that always answered *unreadable* scored highest overall by correctly labelling the 274 unreadable tracks. It never issued a number.

The colour comparison met its criteria at seeds 43 and 44 and missed them at seed 42. The plan specified no combined pass rule.

[Matched tracklets](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/results/jersey-manuscript-v4/matched.csv) · [Paired results](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/results/jersey-seeds-001-v1/paired.csv) · [Decision counts](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/results/jersey-manuscript-v4/operations.csv) · [Always-unreadable baseline](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/results/jersey-manuscript-v5/operational-reference.csv)

### Independent baseline and failure diagnosis

The [independent baseline](experiments/jersey-independent-001/results.md) tested the historical reader on 128 tracklets from two held-out matches, including 48 labelled unreadable. The reported percentages weight matches equally and restore the proportion of unreadable cases in each match. An explicit unreadable prediction can be correct. Abstaining counts as an error in whole-cohort accuracy.

| Frame policy | Weighted accuracy | Decision coverage | Median CPU time |
|---|---:|---:|---:|
| One midpoint | 18.14% | 78.30% | 18.2 ms |
| Five uniform frames | 21.03% | 70.30% | 48.7 ms |
| Full tracklet | 20.98% | 71.75% | 3,354 ms |

Five frames cut processing time sharply, but coverage missed the 90% requirement. The one-sided 95% lower bound on the paired accuracy difference was −14.71 percentage points, below the registered −2 point limit. Similar point estimates were insufficient to establish non-inferiority.

The [development diagnosis on game 8](experiments/jersey-game8-diagnosis-001/results.md) separated classification from confidence filtering. With five frames, the correct number ranked first on 120 of 321 readable tracklets. Using every frame raised that to 121. The historical 0.35 and 0.60 thresholds suppressed 58 of the 120 correct candidates. Temperature scaling and alternative decision rules missed the coverage requirements. Low confidence alone cannot tell us whether a shirt is readable.

### Three-model development comparison

This original comparison used **seed 42** for all three readers, including the whole-number reader. Each fold trained on two matches and held out the third. The table reports the first-choice number on **known-number tracklets**. The historical independent baseline included unreadable cases and used a different scoring rule.

![Five-frame top-1 accuracy by held-out match, kit exposure and whether the number appeared in fitting.](results/jersey-colour-001/comparison.png)

| Five-frame reader | Same-match holdouts | Held-out match | Unfamiliar kit, familiar number | Gains / losses vs previous row |
|---|---:|---:|---:|---:|
| [Whole number](experiments/jersey-lomo-001/results.md) | 267/282 | 152/950 (16.0%) | 35/475 | — |
| [Tens and units](experiments/jersey-digit-001/results.md) | 269/282 | 172/950 (18.1%) | 51/475 | 53 / 33 |
| [Tens and units with stronger colour augmentation](experiments/jersey-colour-001/results.md) | 269/282 | 178/950 (18.7%) | 66/475 | 61 / 55 |

The same-match column counts fold observations. Each gain is a previously wrong reading corrected on the same held-out tracklet. A loss is the reverse. On game 9 both digit readers got 77 of 324 right, yet switching readers fixed 18 errors and introduced 18 others.

At seed 42, the digit head missed its five-point improvement target. Colour augmentation fell nine readings short of the 75/475 unfamiliar-kit target. **All three readers scored 0/181 on numbers absent from training in that comparison.** Kit, player and match identity overlap here, so the comparison cannot isolate a causal effect of colour. [Paired results](results/jersey-colour-001/verification.json) · [Frozen external protocol](experiments/jersey-external-001/protocol.md)

The [Revision 5 supplement](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/paper/supplement/jersey-supplement-r5.pdf) corrects a historical double count. Fourteen tracks belonged to both the absent-number group and the group with a familiar kit but an unseen kit–number pairing. The two groups contain **252 distinct tracks** (181 + 71).

## Object detection

The recovered YOLO26s detector distinguishes players, goalkeepers, referees and the ball. Its [validation replay](docs/detection-audit.md) found a large difference between detecting people and detecting the ball.

![Precision and recall by class. Player recall was 97.2%, goalkeeper recall 92.9%, referee recall 88.8% and ball recall 45.7%.](docs/figures/detection-by-class.svg)

**Ball tracking remains a weak point.** All 35 labelled balls were small. A separate check at confidence 0.25 and IoU ≥0.50 matched 16 of them. The Lab rejects implausible jumps and can interpolate gaps of at most 0.4 seconds under continuity checks. Interpolation cannot recover evidence of who touched the ball. When the closest player cannot be established reliably, control stays unknown.

All 12 validation filename prefixes also appeared in training. The archive lacks confirmed match groups, so the replay cannot establish generalisation to new fixtures. [Class metrics and size breakdown](results/detection-validation-001/aggregate.json) · [Ball-control limitations](lab/LIMITATIONS.md)

## Multi-object tracking

The [motion-only ByteTrack control](experiments/motion-control-002.md) isolated the task of linking boxes over time. All 733,002 input boxes matched ground truth exactly. Across 57 sequences the tracker scored **72.667% HOTA**, **78.905% IDF1** and **2,100 identity switches**. The result excludes detector errors. The [Phase 6 footage check](#referee-tracking-check) uses video detections and unlabelled flags, so the switch counts have different meanings.

<details>
<summary>Historical tracking configurations and their limits</summary>

![Recovered tracking metrics at different appearance weights, before and after tracklet postprocessing.](results/tracking-audit-001/historical-sweep.png)

| Recovered configuration | HOTA (%) | IDF1 (%) | MOTA (%) | ID switches |
|---|---:|---:|---:|---:|
| HSV colour baseline | 21.242 | 22.118 | 0.13356 | 52,701 |
| Pretrained OSNet, 60:40 | 73.990 | 81.132 | 95.408 | 1,840 |
| Fine-tuned OSNet, 60:40 | 75.989 | 83.649 | 95.492 | 1,627 |
| Fine-tuned OSNet, 50:50 | 76.382 | 84.133 | 95.498 | 1,555 |
| Fine-tuned OSNet, 50:50, postprocessed | 76.352 | 84.112 | 95.430 | 1,526 |

At 50:50, postprocessing coincided with 29 fewer switches and slightly lower HOTA, IDF1 and MOTA. The historical summaries lack complete input hashes, frame coverage and predictions for each run. They cannot support a controlled comparison against the motion-only run or isolate the effect of appearance matching. [Audit](docs/tracking-reid-audit.md)

</details>

## Player re-identification

The local tracker combines spatial overlap with appearance features from OSNet x0.25. A visually inconsistent match can be rejected even when the boxes overlap. The [ReID audit](docs/tracking-reid-audit.md) traced how the original player crops, identity labels and appearance features entered this process.

The checkpoint records **87.1% rank-1 retrieval** as historical metadata. All three source games occur on both sides of a split with 47 training sequences and ten validation sequences. Query and gallery images can even come from the same track. An independent test needs separate fixtures and a controlled tracker comparison using identical detections.

## Multi-view foul recognition

The [reference replay](experiments/validation-replay-001.md) scores a selected incident by averaging four V7c foul scores at a threshold of 0.50. A historical input-type error appeared on all 29 four-view cases. Padding had promoted shorter inputs to float32. Explicit conversion to float32 allowed the same code path to score all 411 incidents.

![Of 377 fouls, 283 were correctly identified and 94 missed. Of 34 no-foul incidents, 20 were correct and 14 flagged as fouls.](docs/figures/foul-replay.svg)

**Balanced accuracy was 66.94%, ROC-AUC 0.7093 and macro F1 0.5550.** The [95% bootstrap interval](results/validation-replay-001/uncertainty.json) for balanced accuracy was 58.27–75.24%. Resampling incidents within each class cannot account for dependence between plays from the same match.

Fouls made up 91.7% of the cohort. Of 114 predictions of no foul, 94 were actually fouls. This imbalance makes overall accuracy a poor guide to performance on the minority class.

The four heads disagreed on 181 incidents. Errors occurred in 68 of those cases and in 40 of the 230 unanimous decisions. Six predictions with confidence of at least 0.90 were wrong. The [validation analysis](experiments/validation-analysis-001.md) also compares camera counts and thresholds. The view groups contain different plays, and threshold exploration reused the validation labels.

<details>
<summary>Validation curves, error counts and confidence distributions</summary>

| ROC curve | Precision and recall |
|---|---|
| ![ROC curve from the 411-incident V7c replay.](results/validation-analysis-001/roc.png) | ![Precision–recall curves for both classes with their prevalence levels.](results/validation-analysis-001/precision-recall.png) |
| **Confusion matrix** | **Score distributions** |
| ![Counts of correct and incorrect decisions at 0.50.](results/validation-analysis-001/confusion-matrix.png) | ![Distribution of ensemble scores for correct and incorrect decisions.](results/validation-analysis-001/score-distributions.png) |

[Per-class report](results/validation-analysis-001/classification-report.csv) · [Aggregate analysis](results/validation-analysis-001/analysis.json) · [Exploratory thresholds](results/validation-analysis-001/validation-thresholds.csv)

</details>

The historical VARS scores lack incident identifiers. A [paired comparison](docs/vars-protocol.md) requires authorised videos, a consistent binary mapping and both sets of predictions joined by ID with complete coverage of all 411 incidents.

## Computational efficiency

The timings below measure different operations on their recorded systems. Adding them together would give a misleading estimate of full-video throughput.

| Component | Recorded cost | Scope |
|---|---:|---|
| [YOLO26s](docs/detection-audit.md) | 51.14 ms/image | CPU inference at batch size 32. Excludes video decoding and tracking. |
| [Motion-only tracking](experiments/motion-control-002.md) | 0.849 ms/frame | 42,750 CPU updates in 36.30 seconds. Excludes detection, feature extraction and evaluation. |
| [Historical shirt reader](experiments/jersey-independent-001/results.md) | 48.7 ms/tracklet | Five-frame median CPU service time, including crop reads. The full policy read 62,983 JPEGs across 128 tracklets. Five frames needed 640. |

![Weighted jersey accuracy, decision coverage and unreadable recall alongside measured service times.](results/jersey-independent-001/accuracy-and-latency.png)

A serial confidence stop saved 3.1% of median time against its 20% target. The [digit refits](experiments/jersey-colour-001/results.md) used 4,033,168 parameters each, down from 4,135,648. At seed 42, total fitting time across folds was 64.7 minutes for the whole-number reader, 88.7 for the digit reader and 65.7 with stronger colour augmentation. The runs shared a GPU.

A [separate timing study](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/paper/supplement/jersey-supplement-r5.pdf) measured the nine original checkpoints on an RTX 5070 Ti Laptop GPU. Across the three readers, median time per track was **10.39–11.87 ms for five frames** and **395.61–442.42 ms for all frames**. Each setting used 18 distinct tracks with three repetitions. Timing began with stored player crops and ended with pooled scores. Detection and tracking were outside the measurement.

## Limitations

- **Identity and movement.** Occlusions, camera cuts, poor landmark coverage and hidden feet can interrupt a track. Better pitch-line agreement alone cannot establish physical accuracy. [Lab limitations](lab/LIMITATIONS.md)
- **Generalisation.** All three jersey seeds reuse the same three development matches and six squads. The whole-number reader used only seed 42. Several tracklets can belong to one player, and familiar tracks share clips with training examples. The detector, ReID and foul archives also have unresolved split or provenance limits.
- **Deployment.** The Lab is a local, single-worker research tool without accounts. It has no verified end-to-end accuracy or real-time throughput claim.
- **Access and reuse.** Private footage, model weights and individual predictions are excluded. The repository has no top-level licence file. Check the [third-party notices](lab/README.md#third-party-notices-and-licensing) and [footage record](lab/FOOTAGE.md) before reuse.

## Next steps

The next scientific milestone is to **secure independent matches and freeze the evaluation cohort before scoring**. Each task needs its own reference labels.

| Question | Evidence still needed |
|---|---|
| Does the scanner find incidents in continuous play? | [Unseen full matches](lab/EVALUATION.md), independently reviewed from start to finish, including negative passages. The [VARS comparison](docs/vars-protocol.md) is a separate study of selected incidents. |
| Are identities and distances reliable? | Label players, officials and occlusions across fixtures. Compare against reference trajectories, reporting errors alongside measured time. |
| Is the ball consistently visible to the system? | Score visible detections by size and distance. Count interpolated positions separately and verify control against annotated events. |
| Do the jersey results transfer? | The [three-seed comparison](#three-seed-results) is complete. Independent evaluation under the [frozen protocol](experiments/jersey-external-001/protocol.md) still requires 144 new fixtures with readable and unreadable examples. |

The [research roadmap](ROADMAP.md) records the original plans. For the current jersey results, see the [standalone study](https://github.com/crestadev/foulpraisal-jersey-study).

## Manuscript

**[Beyond Within-Match Accuracy](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/paper/jersey-recognition-r5.pdf)** is the current unpublished jersey manuscript (Revision 5, 1 January 2027). The [standalone repository](https://github.com/crestadev/foulpraisal-jersey-study) includes the [supplement](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/paper/supplement/jersey-supplement-r5.pdf), [aggregate results](https://github.com/crestadev/foulpraisal-jersey-study/tree/main/results) and [citation metadata](https://github.com/crestadev/foulpraisal-jersey-study/blob/main/CITATION.cff).

- [Robust and Resource-Efficient Computer Vision for Player Tracking, Identity Preservation and Action Recognition in Football Videos](docs/manuscripts/robust-resource-efficient-computer-vision.md) is the broader draft covering the system, recovered experiments and engineering checks.
- The [earlier jersey draft](docs/manuscripts/jersey-cross-match.md) preserves the original single-seed comparison for reference.

## Reproducibility

**Jersey study.** Follow the [Revision 5 reproduction instructions](https://github.com/crestadev/foulpraisal-jersey-study#reproduce-the-results) in the standalone repository to rebuild the tables and figures from aggregate records.

**Broader project.** [Protocols and reports](experiments/) · [Aggregate results](results/) · [Scripts](scripts/) · [Recovery inventory](docs/recovery.json) · [Reference preservation](docs/reference-preservation.md) · [Literature matrix](docs/literature-matrix.md)

**Verify the three README charts** from the repository root with Python 3.12. This uses only the standard library and the published tracking, detection and foul records. Omit `--check` to regenerate just those three SVGs.

```sh
python scripts/render_readme_charts.py --check
```

**Run the research tests** in a separate Python 3.12 environment. The commands below use the CPU wheels from the analysis environment. The original jersey refits used PyTorch 2.7.0 and torchvision 0.22.0 with CUDA 12.8.

```sh
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Checks against sealed predictions and individual tracklets require the private archive. The Lab has [separate backend and frontend checks](lab/README.md#tests) and a [Phase 6 verification record](lab/README.md#phase-6-verification). Early recovery work was retrospective. The original jersey comparisons followed recorded protocols. Revision 5 identifies the always-unreadable comparison as post hoc.

[Original Foulpraisal application](https://github.com/crestadev/Foulpraisal) · [Citation details](CITATION.cff)
