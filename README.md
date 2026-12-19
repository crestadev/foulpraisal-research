# Foulpraisal Research

Foulpraisal Research is a football-broadcast computer-vision programme spanning object detection, multi-object tracking, person re-identification (ReID), jersey-number recognition, multi-view foul recognition, camera motion compensation, pitch calibration and movement analytics. Its work combines recovered-model audits, controlled experiments and a local Research Lab demonstration. The jersey manuscript is one focused investigation, not the scope of the whole programme. Match independence and evidence quality vary by stream and are stated with each result.

The project began as a reconstruction of an earlier football analysis application. Much of the early work therefore consisted of recovering models, checking how they had been evaluated and replacing weak evaluations with controlled ones. That history explains the emphasis here on provenance, registered protocols and results that did not meet their criteria.

## Research portfolio

| Stream | Technical contribution and evidence | Limitation or next evaluation |
|---|---|---|
| Object detection | Recovered the four-class YOLO26s configuration and replayed its validation partition: 0.599 mAP50–95 on 38 images and 905 boxes. [Audit](docs/detection-audit.md) | Match groups are unverified, so this is not evidence of match-independent generalisation. Small-object recall and downstream error propagation remain open. |
| Multi-object tracking | Isolated motion-only ByteTrack association in a controlled 57-sequence test: 72.667% HOTA, 78.905% IDF1 and 2,100 identity switches. [Experiment](experiments/motion-control-002.md) | Input boxes match ground truth exactly; this measures association, not end-to-end tracking from video. |
| Person re-identification | Recovered the OSNet x0.25 checkpoint and audited crop generation, game-level split leakage, and its appearance/confidence association path. The checkpoint's reported rank-1 of 87.1% is metadata, not an independent result. [Audit](docs/tracking-reid-audit.md) | All three source games occur on both sides of the historical split. Match-disjoint retrieval and tracker comparisons remain open. |
| Jersey-number recognition | Compared whole-number, digit-compositional and colour-augmented readers with five-frame tracklet aggregation. The best development refit read 178/950 held-out tracklets (18.7%) and 66/475 unfamiliar-kit tracklets, below the registered target of 75/475. [Reports](experiments/jersey-lomo-001/results.md) · [Digit head](experiments/jersey-digit-001/results.md) · [Colour augmentation](experiments/jersey-colour-001/results.md) | These are three-match development comparisons, not independent validation. The focused investigation is described below. |
| Multi-view foul recognition | Replayed the recovered four-head V7c ensemble on 411 validation incidents: 66.94% balanced accuracy, 0.7093 ROC-AUC and no-foul recall of 20/34. A historical dtype error was identified and corrected. [Analysis](experiments/validation-analysis-001.md) | Foul prevalence is 91.7%; the cohort is small and not established as match-independent. A paired VARS evaluation is blocked on authorised video and annotations. [Protocol](docs/vars-protocol.md) |
| Camera motion compensation | The Lab registers frames within each camera shot using chained homographies, tracks uncertainty and starts a new segment when registration is lost. | Engineering implementation and synthetic checks only; there is no real-video ground-truth accuracy evaluation. |
| Pitch calibration | The Lab maps manually paired image and pitch landmarks to a homography, with robust-fit, residual, leave-one-out and coverage diagnostics. | Synthetic geometry checks only. Residuals indicate internal consistency, not physical accuracy; four points determine an exact fit by construction. |
| Movement analytics | Computes observed distance and speed from trusted, calibrated track samples; the Lab also presents threshold-based sprint counts, trajectories, heatmaps and an estimated ball-control share. | Sprint thresholds are unvalidated; ball control is a nearest-player heuristic, not official possession. Quantitative checks use synthetic truth only; real-match measurement accuracy has not been established. |

These streams have not been jointly evaluated as one end-to-end system. The diagram is a portfolio map of the implemented and researched components, not evidence that every connection has been validated.

```mermaid
flowchart LR
    V1["Broadcast video"] --> D["Object detection<br/>players, ball and officials"]
    D --> C["Player crops"]
    C --> R["Person ReID<br/>OSNet appearance embeddings"]
    D --> T["Multi-object tracking<br/>ByteTrack association"]
    R --> T
    T --> Tracks["Player tracks"]
    Tracks --> J["Jersey-number reader<br/>advisory identity evidence"]
    V1 --> M["Camera motion compensation<br/>per-shot homographies"]
    Tracks --> P["Pitch projection"]
    M --> P
    L["Pitch landmark pairs"] --> K["Pitch calibration<br/>homography and diagnostics"]
    K --> P
    P --> A["Movement analytics<br/>observed distance and speed"]
    A --> Lab["Research Lab<br/>inspection and reporting"]
    V1 --> S["Full-match scan<br/>experimental single-view spotting"]
    S --> EVAL["Held-out match evaluation<br/>protocol ready, data pending"]
    GT["Blind full-match annotations"] --> EVAL
    S --> F["Review candidates<br/>one to four camera views"]
    V1 --> F
    V2["Additional incident view(s)"] --> F
```

## Research Lab

The [`lab`](lab) folder holds the Foulpraisal Research Lab, a local demonstration application. It runs detection, tracking, appearance matching, camera compensation, pitch calibration, movement statistics and advisory jersey reading on one computer, shows the speed and distance of each player on an annotated video, and keeps the raw output of every stage inspectable. It is built on the corrected components from the studies here.

The Lab can [scan a full match for possible fouls](lab/README.md#full-match-scan) using frozen V7c weights. Select a recording to see a timeline, ranked candidates and short previews. Open any window in [incident review](lab/README.md#foul-recognition) to inspect it with up to four camera angles. Both workflows run independently of tracking and pitch calibration. Full-match spotting is experimental. The validation replay below evaluated previously selected incidents and provides no estimate of spotting accuracy.

The [independent full-match evaluator](lab/EVALUATION.md) locks the match list and blinded reference events before scanning. It measures event precision, recall, F1 and false alerts per hour, with uncertainty across matches. **Independent results are pending.** The available clips lack the complete, match-disjoint annotations required for this evaluation.

The Lab demonstrates the implementation. Its engineering checks use generated scenes, its jersey readers keep the limits described below, and its calibration, camera compensation and movement analytics have not been validated on real footage. The audits, experiments and reports remain the scientific record. [Lab documentation](lab/README.md) · [Limitations](lab/LIMITATIONS.md)

<img src="lab/baseline/results/screenshots/04-analytics.png" alt="Analytics view of the Research Lab for a generated demonstration scene" width="640">

Captured from the current Research Lab interface using generated demonstration video and scripted detections (not a model). The displayed analytics are illustrative demo output, not a research result; no real footage is shown.

## Multi-object tracking

The tracking work separates association from detection. A controlled motion-only ByteTrack replay on 57 sequences scored 72.667% HOTA and 78.905% IDF1, with 2,100 identity switches. Its 733,002 input boxes match the ground truth exactly, so this is an association control—not end-to-end tracking from video. [Experiment](experiments/motion-control-002.md)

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

In the Lab workflow, camera motion is compensated within shots using chained homographies. Manual image-to-pitch landmarks define a calibration homography; robust-fit, residual, leave-one-out and coverage diagnostics help expose inconsistent or unsupported projections. Measurements outside the supported landmark region, across uncalibrated shots, or from untrusted samples are withheld rather than presented as observed movement.

From trusted projected positions, the Lab reports observed distance and speed, threshold-based sprint counts, player trajectories and team/player/time-filtered heatmaps. Its ball-control display estimates the nearest measured player to the ball and exposes an unknown share; it is not official possession. These are engineering demonstrations with synthetic known-truth checks only. Residuals are internal consistency measures, sprint and smoothing thresholds are unvalidated, and none of these features has real-match accuracy labels. [Lab limitations](lab/LIMITATIONS.md)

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

Independent validation of the jersey readers on newly authorised matches is the main outstanding test. A small repetition of the colour comparison with different seeds would show how much of its six-reading gain is training noise. [Seed plan](experiments/jersey-seeds-001/plan.md) After those, the roadmap lists a learned readability output, appearance comparisons for tracking on match-disjoint data, and the paired VARS evaluation. [Roadmap](ROADMAP.md)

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
