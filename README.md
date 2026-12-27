# Foulpraisal Research

Foulpraisal Research studies how reliably computer vision can follow players, measure movement and identify potential fouls in football broadcasts. The local Research Lab brings together object detection, multi-object tracking, player re-identification (ReID), jersey-number recognition and multi-view foul recognition.

[Run the Lab](lab/README.md#start) · [Explore the research](#research-portfolio) · [Review the tracking comparison](#referee-tracking-check) · [Read the manuscripts](#manuscript) · [Reproduce the studies](#reproducibility)

**Current status** · Phase 6 improves tracking through overlaps, separates officials from player statistics and adds checks for pitch alignment and camera drift. Phase 5 provides a frozen evaluation workflow for full-match foul spotting. Independent spotting results are still pending.

## Research portfolio

| Stream | Technical contribution and evidence | Limitation or next evaluation |
|---|---|---|
| Object detection | Recovered the four-class YOLO26s configuration and replayed its validation partition: 0.599 mAP50–95 on 38 images and 905 boxes. [Audit](docs/detection-audit.md) | Match groups are unverified, so this is not evidence of match-independent generalisation. Small-object recall and downstream error propagation remain open. |
| Multi-object tracking | Isolated motion-only ByteTrack association in a controlled 57-sequence test: 72.667% HOTA, 78.905% IDF1 and 2,100 identity switches. [Experiment](experiments/motion-control-002.md) | Input boxes match ground truth exactly; this measures association, not end-to-end tracking from video. |
| Person re-identification | Recovered the OSNet x0.25 checkpoint and audited crop generation, game-level split leakage, and its appearance/confidence association path. The checkpoint's reported rank-1 of 87.1% is metadata, not an independent result. [Audit](docs/tracking-reid-audit.md) | All three source games occur on both sides of the historical split. Match-disjoint retrieval and tracker comparisons remain open. |
| Jersey-number recognition | Compared whole-number, digit-compositional and colour-augmented readers with five-frame tracklet aggregation. The best development refit read 178/950 held-out tracklets (18.7%) and 66/475 unfamiliar-kit tracklets, below the registered target of 75/475. [Reports](experiments/jersey-lomo-001/results.md) · [Digit head](experiments/jersey-digit-001/results.md) · [Colour augmentation](experiments/jersey-colour-001/results.md) | These are three-match development comparisons, not independent validation. The focused investigation is described below. |
| Multi-view foul recognition | Replayed the recovered four-head V7c ensemble on 411 validation incidents: 66.94% balanced accuracy, 0.7093 ROC-AUC and no-foul recall of 20/34. A historical dtype error was identified and corrected. [Analysis](experiments/validation-analysis-001.md) | Foul prevalence is 91.7%; the cohort is small and not established as match-independent. A paired VARS evaluation is blocked on authorised video and annotations. [Protocol](docs/vars-protocol.md) |
| Camera motion compensation | Registers each shot and uses visible pitch markings to check drift during pans. [Drift correction](lab/README.md#checking-camera-drift-during-pans) | Registration can fail during blur, cuts or rapid zoom. Corrections require sufficient visible paint. |
| Pitch calibration | Fits a pitch projection from manually paired landmarks and checks its consistency, coverage and alignment with painted lines. [Calibration and foot positions](lab/README.md#checking-pitch-alignment-and-foot-positions) | A small fitting error can coexist with poor alignment far outside the marked area. |
| Movement analytics | Estimates speed and distance along trusted sections of a player's path. Reports measured time, sprints, heatmaps and estimated ball control. [Movement guide](lab/README.md#individual-speed-and-distance) | Real-match distance and speed still need reference trajectories. Ball control depends on which players and ball positions are visible. |

The diagram shows how the components fit together. Each study below evaluates a specific part of the system.

```mermaid
flowchart LR
    V1["Broadcast video"] --> D["Object detection<br/>players, ball and officials"]
    D --> C["Player crops"]
    C --> R["Person ReID<br/>OSNet appearance embeddings"]
    D --> T["Multi-object tracking<br/>ByteTrack association"]
    R --> T
    T --> Roles["Track role review<br/>players, goalkeepers and officials"]
    Roles --> Tracks["Player and goalkeeper tracks"]
    Tracks --> J["Optional jersey reader<br/>advisory identity evidence"]
    V1 --> M["Camera motion compensation<br/>per-shot homographies"]
    Tracks --> P["Pitch projection"]
    M --> P
    L["Pitch landmark pairs"] --> K["Pitch calibration<br/>homography and diagnostics"]
    K --> P
    P --> A["Movement analytics<br/>observed distance and speed"]
    A --> Lab["Research Lab<br/>inspection and reporting"]
    V1 --> S["Full-match scan<br/>experimental single-view spotting"]
    Held["Reserved matches and<br/>blinded event labels"] --> EVAL["Lock cohort, run frozen scanner<br/>and score events"]
    S --> F["Review candidates<br/>one to four camera views"]
    V1 --> F
    V2["Additional incident view(s)"] --> F
```

## Research Lab

The [Research Lab](lab/README.md) runs locally. Start with the [requirements](lab/README.md#requirements) and [setup instructions](lab/README.md#install). Real-video analysis needs authorised footage and local model weights. The generated demo can exercise the interface without private footage.

### Phase 6 · Tracking and player movement

| Capability | What changed |
|---|---|
| Annotated playback | Labels stay relative to their tracks. Short display-only gaps are marked with an asterisk. Speed and distance appear only when available. Jersey recognition can be switched off. |
| Crowded encounters | The tracker checks closer views of overlapping players against position, appearance and kit colour. Unresolved contacts stay visible for review and are excluded from individual movement estimates. |
| Officials | The Lab resolves roles across frames before assigning teams. [Raw inference](lab/README.md#checking-referee-and-player-labels) shows the detector label, final role and supporting evidence when they disagree. |
| Camera and foot positions | Separate copies let reviewers refine pitch landmarks and visible boot positions, correct camera drift and [check the far touchline](lab/README.md#checking-the-far-touchline) without changing the original analysis. |
| Comparison tools | [Compare tracking runs](lab/README.md#comparing-tracking-runs) on identical detections or [compare different recordings](lab/README.md#comparing-different-match-recordings) using coverage and rates within each clip. |

### Referee tracking check

The same 14-second [Ajax v Utrecht recording by FCUFAN](lab/FOOTAGE.md#ajax-v-utrecht-movement-check) was analysed before and after the role changes. Both runs used identical full-frame detections, camera registration and pitch calibration, with jersey recognition off.

| Diagnostic | Earlier run | Phase 6 update |
|---|---:|---:|
| Gaps followed by the same ID returning | 62 | 43 |
| ID-change flags on 8,458 adjacent links available in both runs | 6 | 1 |
| Flags involving a player and an official | 5 | 0 |
| Player tracks with sufficient measured time | 23 of 37 | 22 of 31 |

The central referee kept one ID across 408 observed frames. The update removed an official's 4.02 m from the player statistics. The remaining flag involved two overlapping players whose earlier IDs reappeared after separation. **This clip was used for development.** The counts describe tracking behaviour on that clip. Independent identity labels are still needed to measure switch accuracy. [Comparison and limitations](lab/FOOTAGE.md#referee-follow-up-on-the-same-segment)

### Phase 5 · Full-match foul evaluation

For exploratory review, [scan a recording](lab/README.md#full-match-scan) with the frozen V7c models, inspect ranked candidate clips and open [incident review](lab/README.md#foul-recognition) with up to four camera angles. These workflows run independently of player tracking and pitch calibration.

For an independent study, **reserve unseen matches before using either interactive workflow**. The [evaluator](lab/EVALUATION.md) locks the cohort and blinded labels before scanning. It pairs alerts and reference events one to one, with a primary tolerance of ±3 seconds. It reports precision, recall, F1, false alerts per hour and uncertainty across matches. The 411-incident replay below covers preselected plays. Measuring missed events across entire broadcasts requires complete held-out matches and annotations.

[Engineering checks](lab/README.md#phase-6-verification) · [Known limitations](lab/LIMITATIONS.md) · [Footage and permissions](lab/FOOTAGE.md)

<img src="lab/baseline/results/screenshots/04-analytics.png" alt="Analytics view of the Research Lab for a generated demonstration scene" width="640">

*Earlier Lab interface showing generated video and scripted detections. The figures illustrate the analytics display.*

## Multi-object tracking

The tracking work separates association from detection. A controlled motion-only ByteTrack replay on 57 sequences scored 72.667% HOTA and 78.905% IDF1, with 2,100 identity switches. Its 733,002 input boxes match the ground truth exactly. This isolates association performance. The [Phase 6 clip comparison](#referee-tracking-check) instead follows detections from video and uses unlabelled diagnostic flags. [Controlled experiment](experiments/motion-control-002.md)

The recovered local tracker adds per-track appearance features and confidence-scaled fusion of spatial and appearance costs, with gating for dissimilar features. A separate postprocessor links nearby tracklets using overlap and velocity compatibility, then interpolates short gaps. These mechanisms target identity continuity through temporary occlusion and re-entry; they have not been validated as a complete system on independent match footage.

The recovered tracking summaries are historical results from the 57-sequence training release, not a controlled detector-to-track evaluation:

| Recovered configuration | HOTA (%) | IDF1 (%) | MOTA (%) | ID switches |
|---|---:|---:|---:|---:|
| HSV colour baseline | 21.242 | 22.118 | 0.13356 | 52,701 |
| Pretrained OSNet, 60:40 | 73.990 | 81.132 | 95.408 | 1,840 |
| Fine-tuned OSNet, 60:40 | 75.989 | 83.649 | 95.492 | 1,627 |
| Fine-tuned OSNet, 50:50 | 76.382 | 84.133 | 95.498 | 1,555 |
| Fine-tuned OSNet, 50:50, postprocessed | 76.352 | 84.112 | 95.430 | 1,526 |

At 60:40, fine-tuning coincided with 213 fewer switches and a 2.517-point higher IDF1 than the pretrained entry. At 50:50, postprocessing removed 29 switches while slightly lowering HOTA, IDF1 and MOTA. The run summaries lack complete per-run input digests, frame coverage and predictions; the arithmetic check supports consistency with this training release but not identical historical inputs. These scores are not comparable to the motion-only control above, and they do not establish that appearance caused the differences. [Audit and historical results](docs/tracking-reid-audit.md)

## Player re-identification

The ReID work recovers and audits the fine-tuned OSNet x0.25 crop and training pipeline, then traces how its embeddings enter ByteTrack's appearance/confidence association. The recipe uses identity-balanced metric-learning batches with triplet and classification losses. The checkpoint stores a rank-1 value of 0.8707483, but that is metadata rather than an independently reproduced retrieval result. The default split uses 47 fit and ten validation sequences; all three source games occur on both sides, and query/gallery crops can come from the same track. It therefore does not establish cross-camera or match-independent identity recognition. [Tracking and ReID audit](docs/tracking-reid-audit.md)

![Historical tracking sweeps across nominal appearance weights, with and without tracklet postprocessing.](results/tracking-audit-001/historical-sweep.png)

*Recovered historical association summaries. Incomplete per-run provenance means these curves cannot isolate the causal effect of fine-tuned ReID or establish an independent optimum.*

The historical sweep above is an association result, not a standalone ReID retrieval benchmark. The audit documents the engineering changes and their limits; OSNet, metric learning and ByteTrack are prior methods, not novel contributions of this repository. A match-disjoint retrieval study and controlled appearance ablation remain open.

## Multi-view foul recognition and action understanding

The foul study treats an incident across multiple broadcast views as a classification example. The recovered four-head V7c ensemble averages its foul scores and uses a 0.50 reference threshold. On the accepted 411-incident replay, balanced accuracy was 0.6694, ROC-AUC 0.7093 and macro F1 0.5550. The cohort contains 377 fouls and 34 no-foul incidents: no-foul recall was 20/34 (0.588), while 94 fouls were missed. Foul prevalence was 91.7%; the score is not calibrated on an independent cohort. [Validation analysis](experiments/validation-analysis-001.md)

![ROC curve for the recovered foul ensemble on the accepted validation replay.](results/validation-analysis-001/roc.png)

*The ROC curve summarizes the imbalanced validation replay. Performance on new matches and the Lab's raw-video workflow remains unverified. The comparison with VARS still requires authorized video and annotations.*

This is incident-level foul classification, not a general action-recognition benchmark. The existing analysis also reports head disagreement and performance by view count, but those groups contain different incidents and class mixes; they do not measure the causal benefit of adding a camera. Visual error causes and match independence remain unverified.

## Player movement and tactical analysis

The Lab registers frames within each shot using chained homographies. Manual landmark pairs define the pitch projection. Leave-one-out errors and the area covered by landmarks help reviewers judge where the fit is supported. Visible paint can refine the projection during pans. The Lab keeps the previous mapping where evidence is insufficient.

For each uninterrupted run of trusted positions, the Lab fits a smoothing spline. Speed follows the slope of the path and distance follows its turns. A gap breaks the run. **Measured player-time** tells the reader how much of the clip contributed to each estimate. Real-match speed and distance accuracy remain unverified. [Measurement rules](lab/README.md#individual-speed-and-distance)

Ball control uses trusted distances from players to the ball. The Lab rejects implausible jumps, interpolates short gaps of at most 0.4 seconds under continuity checks and reports an unknown share when control is unclear. The archived [detector audit](docs/detection-audit.md) measured 45.7% ball recall on only 35 labelled balls. Distant ball detection remains an open problem. [Lab limitations](lab/LIMITATIONS.md)

## Focused investigation: jersey number recognition

This focused investigation asks whether a model that reads shirt numbers well in one match can do so in another. A jersey reader here takes cropped tracklets of a player, samples up to five frames, scores each with an EfficientNet-B0 and averages the probabilities into one decision.

<img src="docs/figures/jersey-reader.svg" alt="Player crops pass through uniform frame sampling, an EfficientNet-B0 backbone and a whole-number or digit head. Frame probabilities are averaged into one tracklet decision." width="760">

The first study tested the recovered reader on two held-out matches. Five frames cut median crop-to-decision time on a CPU from 3,354 ms to 48.7 ms, but accuracy and coverage fell short of the registered criteria. [Report](experiments/jersey-independent-001/results.md) A diagnosis on a reserved third match showed why. The correct number was ranked first on 120 of 321 readable tracklets, so the decision thresholds were not the main problem. They did suppress 58 correct candidates, and confidence separated unreadable tracklets from misread ones only weakly. [Report](experiments/jersey-game8-diagnosis-001/results.md)

The next step was to refit the historical recipe three times from ImageNet weights, each time holding out one of the three matches in the original training release, and then to change one component at a time.

![Five-frame top-1 accuracy of three jersey readers by held-out match and by exposure of the kit and number in fitting.](results/jersey-colour-001/comparison.png)

All three readers identified about 95% of tracklets from a match they had been fitted on and 16–19% of tracklets from a held-out match. Replacing the 100-way output with separate tens and units predictions raised held-out accuracy from 152 to 172 of 950 tracklets, short of the registered five-point improvement. Stronger colour augmentation raised it to 178 and read 66 of 475 tracklets in an unseen kit against a registered target of 75. The paired gain was 61 tracklets against 55 losses. None of the readers ranked an absent number first on any of 181 opportunities. Accuracy depended heavily on whether the same kit and number had been seen together in fitting. [Whole-number refits](experiments/jersey-lomo-001/results.md) · [Digit head](experiments/jersey-digit-001/results.md) · [Colour augmentation](experiments/jersey-colour-001/results.md)

These three matches belong to the release the original classifier was fitted on, so this is development evidence, not independent validation. A frozen protocol for the independent test fixes the checkpoints, decision rules and paired endpoints before any new match is scored. [Protocol](experiments/jersey-external-001/protocol.md)

## Manuscript

The main report is *Robust and Resource-Efficient Computer Vision for Player Tracking, Identity Preservation and Action Recognition in Football Videos*, a preliminary technical report covering the full research portfolio and its component-level evidence. It distinguishes historical results, controlled evaluations and synthetic engineering checks; it does not claim an end-to-end evaluation. [Read the comprehensive report](docs/manuscripts/robust-resource-efficient-computer-vision.md)

The companion manuscript, *Beyond Within-Match Accuracy*, remains a focused investigation of jersey-number recognition and cross-match generalization. It is a working draft and has not been peer reviewed. [Read the jersey study](docs/manuscripts/jersey-cross-match.md)

## Computational efficiency

Efficiency evidence is component-specific; there is no end-to-end throughput or latency benchmark for detection, tracking, camera compensation and foul recognition together. The controlled motion-only ByteTrack run updated 42,750 frames in 36.30 seconds (0.849 ms per frame) on its recorded CPU, excluding video decoding, detection, feature extraction and evaluation. [Experiment](experiments/motion-control-002.md)

For jersey recognition, five uniform frames needed 640 JPEG reads in place of 62,983 for the 128 tracklets of the independent study, which is where the 3,354 ms to 48.7 ms reduction comes from. A serial confidence stop that ended reading early saved only 3.1% of median time against a 20% target. Of the refits, the digit head has 102,480 fewer parameters than the whole-number head, but fitting took 88.7 minutes against 64.7 on one laptop GPU. Because the runs shared a machine, that difference should not be attributed to the method. Inference latency of the refits has not been measured.

![Weighted accuracy, coverage and unreadable recall of the historical reader beside its measured service time for one, five and all frames.](results/jersey-independent-001/accuracy-and-latency.png)

## Limitations

The refit comparisons use three matches, six squads and one fitting seed per recipe, and tracklets from the same player are correlated. They are reported as counts without intervals. Kit exposure was assessed by eye on sampled crops, and its overlap with player identity cannot be separated here. Every jersey experiment starts from supplied crops, so errors from upstream detection and tracking are not included. Detection match groups are unverified; the tracking control uses ground-truth boxes; historical ReID splits include the same source games on both sides; and the foul cohort is heavily imbalanced and not established as match-independent. Camera compensation, calibration and movement checks use synthetic truth, not real-match accuracy labels. The VARS comparison is blocked on video access. Source footage, model weights and per-tracklet predictions are licensed or private and are not published. The repository has no licence file yet, and the Research Lab depends on components whose terms are still to be resolved ([notices](lab/README.md#third-party-notices-and-licensing)).

## Next steps

- **Foul spotting** needs unseen, fully annotated matches for the [frozen full-match evaluation](lab/EVALUATION.md). The separate [paired VARS comparison](docs/vars-protocol.md) needs authorised video and incident IDs for all 411 cases.
- **Tracking and movement** need independent player and official identities, labelled occlusions and reference trajectories. [The tracking audit](docs/tracking-reid-audit.md) describes the limitations of the earlier splits.
- **Ball detection** needs recall by object size and distance, with visible detections scored separately from interpolated positions.
- **Jersey recognition** has a [frozen independent protocol](experiments/jersey-external-001/protocol.md) and a [seed-variability plan](experiments/jersey-seeds-001/plan.md). Both remain pending.

See the [research roadmap](ROADMAP.md) for the experimental plans.

## Reproducibility

Experimental protocols and reports are in [experiments](experiments), aggregate results and figures in [results](results), and the scripts that produced them in [scripts](scripts). Audits of the recovered code and assets are in [docs](docs), together with a [literature matrix](docs/literature-matrix.md) that records the related work behind each study. The recovery, replay and audit work in the early streams was not preregistered. The jersey studies that followed each have a protocol committed before the relevant fitting or scoring, and a report that keeps failed criteria visible. Only the baseline study scored matches outside the original release, and the refit comparisons are development evidence.

The repository needs Python 3.12. The CPU wheels used for the audits and analyses can be installed as follows. The jersey refits used PyTorch 2.7.0 and torchvision 0.22.0 built for CUDA 12.8.

```sh
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Most tests run from a clean checkout. The checks that verify sealed predictions and tracklet-level results need the private archive and source data. [Recovery inventory](docs/recovery.json) · [Reference preservation](docs/reference-preservation.md)

The Research Lab has its own installation, startup and test instructions in [lab/README.md](lab/README.md).

The upstream application is [Foulpraisal](https://github.com/crestadev/Foulpraisal). Citation details are in [CITATION.cff](CITATION.cff).
