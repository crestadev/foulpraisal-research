# Robust and Resource-Efficient Computer Vision for Player Tracking, Identity Preservation and Action Recognition in Football Videos

**Preliminary technical research report**
Prepared 6 December 2026 · Foulpraisal Research

## Abstract

This report synthesizes documented work on computer vision for football broadcast video, with emphasis on multi-object tracking, player identity preservation and multi-view foul recognition. The portfolio also includes YOLO26 object detection, jersey-number recognition, camera motion compensation, pitch calibration, movement estimation and a local Research Lab. Evidence comes from recovered implementation records, archived evaluation replays, one controlled motion-only tracking experiment, registered jersey studies and synthetic engineering checks. These evidence types are reported separately.

The recovered four-class YOLO26s detector replayed at 0.599 mAP50–95 on 38 validation images. A motion-only ByteTrack control reached 72.667% HOTA and 78.905% IDF1 on 57 sequences, but received boxes identical to ground truth and therefore does not measure video detection or end-to-end tracking. Historical OSNet appearance sweeps are informative about the recovered implementation but have incomplete provenance and match leakage. A four-head foul ensemble reached 0.6694 balanced accuracy and 0.7093 ROC-AUC on 411 validation incidents with 91.7% foul prevalence; its no-foul recall was 20/34. Calibration, camera and movement verification use synthetic truth, not authorized match footage. No combined system score is available. The work is best read as an evidence-led technical programme and a set of scoped baselines, not as a validated end-to-end product or a claim of new model novelty.

**Keywords:** football video, multi-object tracking, person re-identification, action understanding, camera motion, pitch calibration, resource efficiency

## 1. Introduction

Football broadcast video presents several connected but distinct computer-vision problems. Players, officials and the ball must be detected at different scales; tracks must persist through occlusion, camera motion and re-entry; appearance features may help distinguish visually similar players; and incident-level decisions may require evidence from several camera views. Calibrated projections can support spatial summaries, but only where the image-to-pitch mapping and camera state are sufficiently known. Each stage has its own data, failure modes and evaluation protocol.

Foulpraisal Research began by recovering components from an earlier football-analysis application and auditing the provenance of its models and results. The resulting portfolio covers object detection, ByteTrack association, fine-tuned OSNet ReID, motion-appearance fusion, tracklet postprocessing, jersey-number recognition, multi-view foul classification, pitch calibration, camera motion compensation and movement/tactical analysis. Its local Research Lab exposes part of this pipeline for inspection.

This report has three aims: consolidate the component evidence in one place; distinguish historical summaries from controlled and synthetic checks; and state what would be required to evaluate a complete system. “Robust” and “resource-efficient” describe the research goals in the title, not a result established across all components. The project does not claim that its association, calibration or foul components have been validated together on independent matches. Its technical contributions are recovery, implementation and evaluation work; ByteTrack, OSNet and the broader methods are prior work.

The jersey-number studies are a separate, focused investigation of cross-match generalization. They are summarized here as one component and remain available as a [specialized companion manuscript](jersey-cross-match.md).

## 2. Related work

SoccerNet-Tracking provides a football-specific benchmark with short sequences and a longer half, and documents the importance of sequence-to-match grouping when assessing generalization [1]. ByteTrack’s low-confidence second association stage is a strong baseline for detection-based MOT, while HOTA separates detection and association quality more explicitly than a switch count alone [2, 3]. The local motion-only control uses supplied boxes and is not comparable to the raw-video benchmark task.

OSNet learns multi-scale person-retrieval features [4]. Recent soccer tracking work extends appearance matching with domain cues, adaptive association and tracklet linking [5]. SoccerNet game-state reconstruction combines detection, tracking, identity, jersey reading and pitch mapping, and uses oracle substitutions to localize error [6]. These works establish that cue fusion and integrated football player identification are active prior art. The present repository does not establish a novel fusion method or a result superior to these systems.

For multi-view action understanding, VARS fuses clips from several views of an incident and studies foul type and severity [7]. The Foulpraisal replay instead evaluates a recovered binary foul/no-foul ensemble on cached incident predictions. The label spaces and evaluation conditions differ, so their scores are not directly comparable. Prior jersey-recognition work studies temporal aggregation and uncertainty on SoccerNet data [8, 9]; it motivates the companion study but does not make jersey recognition the scope of this report.

The repository’s [literature matrix](../literature-matrix.md) records these and other methodological precedents, along with comparison requirements. No exhaustive systematic review or pooled cross-paper comparison is claimed.

## 3. Methodology and evidence conventions

The report uses only existing repository records and figures. It introduces no new model runs, footage review, experiments or test results. Four evidence classes are kept distinct:

1. **Recovered historical results** are metrics or implementation details preserved from the original application and its run summaries. Missing inputs or run provenance are stated; these results are not silently treated as reproducible.
2. **Archived replays** rerun a specified evaluation on available data, such as the YOLO26 validation partition and the accepted foul-prediction replay. A replay can verify the recorded cohort and arithmetic without recreating model training or establishing independent matches.
3. **Controlled component experiments** isolate a question within a defined scope. The motion-only ByteTrack control isolates association by supplying boxes that exactly match ground truth. It is not a detector-to-tracker test.
4. **Synthetic engineering checks** compare outputs with generated ground truth for known geometry or motion. They verify software behavior on those constructions, not physical accuracy on football footage.

The jersey investigations use registered protocols and their own cohorts. Their independent baseline and later three-match development refits answer different questions and are not pooled. Other recovery, replay and audit work was not preregistered. Match independence is not established for the detector validation images, the recovered ReID splits, the historical tracking sweeps or the foul cohort. The reports provide task-specific measures; this manuscript does not combine them into an end-to-end score.

The main evidence sources are the [detection audit][11], [tracking and ReID audit][12], [motion-only control][13], [foul validation analysis][14], [jersey baseline][15], [jersey refit comparison][16] and the Lab’s [synthetic checks][20] and [limitations][18].

## 4. System architecture

The portfolio has a video-understanding path for players and a separate incident-level foul research path. The diagram maps intended component relationships; it does not assert that every edge has been jointly evaluated.

```mermaid
flowchart LR
    V["Broadcast frames"] --> D["YOLO26s object detection<br/>ball, goalkeeper, player, referee"]
    D --> C["Player crops"]
    C --> R["Fine-tuned OSNet<br/>appearance embeddings"]
    D --> T["ByteTrack<br/>motion association"]
    R --> T
    T --> I["Tracks and tracklets"]
    I --> J["Optional jersey reader<br/>advisory identity evidence"]
    V --> M["Camera motion compensation<br/>chained homographies per shot"]
    L["Manual pitch landmarks"] --> H["Pitch calibration<br/>image-to-pitch homography"]
    I --> P["Trusted pitch projection"]
    M --> P
    H --> P
    P --> A["Movement and tactical summaries<br/>distance, speed, sprints, paths, heatmaps"]
    B["Ball detections and trusted player positions"] --> BC["Estimated ball control<br/>nearest-player heuristic"]
    V1["Incident view 1"] --> F["Four-head foul ensemble<br/>separate research evaluation"]
    V2["Additional incident views"] --> F
```

In the current Lab, a browser interface communicates with a localhost FastAPI service. A single-worker queue runs the headless pipeline and writes raw per-frame records for later inspection and reanalysis. The five interface sections are **Overview and Analysis**, **Pitch Calibration**, **Match Analytics**, **Tactical Analysis**, and **Research Lab**. The latter exposes raw inference records and research documents; the application does not run the multi-view foul ensemble. Its generated demonstration uses scripted detections, so those screens are not model-validation results [17, 18].

## 5. Component-level experiments

### 5.1 YOLO26 object detection

The recovered detector is a four-class YOLO26s checkpoint with class order ball, goalkeeper, player and referee. The audit matched the deployed and archived best-weight files and reconstructed the training configuration; training was not repeated. The archived training record reports a 100-epoch run, while the validation replay evaluates the recovered weight on 38 images with 905 labeled boxes. The associated split contains 612 training and 13 test images; the test labels were inventoried but test performance was not evaluated [11].

### 5.2 Multi-object tracking and identity association

ByteTrack uses Kalman-filtered motion and staged detection association [2]. The recovered local implementation adds per-track appearance embeddings, confidence-scaled spatial/appearance cost fusion and feature gating. Its postprocessor links nearby tracklets using overlap and velocity compatibility and interpolates short gaps. These mechanisms are intended to preserve identity through ambiguity and re-entry, but their effects were not isolated on independent matches.

The controlled motion-only experiment uses upstream ByteTrack on 57 SoccerNet training sequences. It receives 733,002 anonymous boxes whose coordinates match the ground truth exactly; no pixels, detector or learned appearance features enter the run. The recovered historical sweep separately records HSV and OSNet configurations with varied appearance weights and postprocessing. Its missing per-run detection digests, frame coverage and predictions prevent causal attribution of differences to ReID [12, 13].

In the historical 60:40 spatial-to-appearance summaries, the fine-tuned entry has 213 fewer identity switches and 2.517 percentage points higher IDF1 than the pretrained entry. At 50:50, postprocessing removes 29 switches while slightly reducing HOTA, IDF1 and MOTA. Because the historical runs lack complete per-condition inputs and provenance, these are descriptive contrasts, not isolated estimates of the benefit of fine-tuning or postprocessing [12].

### 5.3 Fine-tuned OSNet ReID

The recovered OSNet x0.25 checkpoint was trained using metric-learning crops from the SoccerNet tracking release. The documented recipe uses identity-balanced batches, triplet and classification losses, and normalized 512-dimensional features. The local tracker smooths per-track appearance features and combines their similarity with spatial costs; low-confidence and dissimilar pairs can be gated [12].

The stored checkpoint rank-1 value (0.8707483) is metadata, not an independently reproduced retrieval score. The default sequence split places game IDs 4, 6 and 9 on both sides, and query/gallery crops for a validation identity can come from the same track. It therefore does not establish cross-camera or match-independent ReID. A match-disjoint retrieval evaluation and a matched appearance ablation remain open.

### 5.4 Multi-view foul recognition and action understanding

The foul experiment replays predictions from a recovered four-head V7c ensemble on 411 accepted validation incidents; the heads were not refit or rerun. The reference decision averages the four foul scores and uses a 0.50 threshold. A historical dtype error was identified and corrected before the accepted replay was analyzed [14].

This is incident-level binary foul classification over multiple views, not general action recognition and not a real-time officiating system. The Research Lab does not contain this model. View-count groups are different incidents with different class mixes, so their score differences do not estimate the causal value of an additional view. A paired VARS comparison on the same authorized incidents and labels has not been completed.

### 5.5 Jersey numbers as a companion stream

The jersey reader samples up to five frames from a supplied player tracklet, applies an EfficientNet-B0 whole-number or digit head, and aggregates frame probabilities. The independent baseline evaluated a frozen reader on two held-out matches; the subsequent whole-number, digit and colour-augmentation refits used three matches from the original training release. These cohorts and endpoints are distinct [15, 16].

The baseline asked whether fewer observations could reduce service time without unacceptable losses in accuracy and coverage. The later development study examined cross-match and kit exposure. Both are evidence about the jersey component only; supplied crops mean upstream detection and association errors are outside those evaluations. The [companion manuscript](jersey-cross-match.md) gives the full methods and negative findings.

### 5.6 Pitch calibration and camera motion compensation

The Lab pairs image points with known pitch landmarks and estimates an image-to-pitch homography. It reports fit and leave-one-out diagnostics, outlier handling and the region supported by the landmark geometry. Four correspondences determine a homography exactly, so their fitted residuals cannot diagnose click error. A synthetic four-point case separately evaluated 300 held-out generated points: median error was 0.175 m and the 95th percentile 0.403 m in the sampled region. This is a known-geometry software check, not a football-pitch accuracy estimate [20].

The current camera method chains homographies within a shot, tracks uncertainty and withholds measurements after excessive drift or a cut until the new shot is calibrated. A synthetic MJPG pan check recorded up to 1.5 pixels of drift over 90 frames. There is no real-footage ground-truth evaluation; systematic error, blur, zoom, non-planar backgrounds and shot reacquisition remain limitations [18]. Earlier translation-only pipeline records are historical and are not presented as performance of the current method.

### 5.7 Movement and tactical analysis

After calibration and camera compensation, the Lab computes distance and speed from trusted observed positions, splits movement at discontinuities, and excludes unsupported extrapolations. It exposes threshold-based sprint counts, trajectories, heatmaps and team/player/time filters. Its ball-control measure estimates the nearest observed player to the ball and reports an unknown share; it is not official possession. Sprint thresholds and smoothing choices are not validated on match footage [17, 18].

An existing synthetic trajectory check used a 29.97-fps ground-truth clip. The corrected timestamp-based calculation estimated 17.96 km/h for an 18.0-km/h path; a fixed 24-fps assumption produced a documented −19.9% speed error. The same fixture included missing observations, a discontinuity and a brief speed spike. These results validate constructed cases only, not player tracking or tactical accuracy in real broadcasts [20].

### 5.8 Computational efficiency

Efficiency measurements have distinct boundaries. The detection replay reports 51.14 ms per image for model inference on CPU at batch size 32, excluding decoding and downstream stages [11]. The motion-only tracker control reports 0.849 ms per frame for tracker updates on its recorded CPU, excluding video decoding, detection, appearance extraction and evaluation [13]. Neither is an end-to-end video throughput measurement.

In the independent jersey baseline, five uniformly sampled frames reduced median crop-to-decision service time from 3,354 ms to 48.7 ms on the recorded CPU. However, the five-frame policy achieved 21.03% whole-cohort accuracy and 70.30% decision coverage, and failed registered criteria; its serial confidence stop saved 3.1% of median time against a 20% target [15]. The separate development refits had different training durations on a shared workstation, so those timings do not establish an augmentation speed effect [16]. No single compute budget has been measured across detection, tracking, calibration, tactical analytics and foul recognition.

## 6. Results

| Component and evidence class | Recorded result | Scope and interpretation |
|---|---|---|
| YOLO26s validation replay | 0.599 mAP50–95; 38 images, 905 boxes. Ball AP50–95 was 0.238 and recall 0.457. | Archived validation partition; match groups unverified. Test split not evaluated. |
| ByteTrack motion-only control | 72.667% HOTA, 62.245% AssA, 78.905% IDF1; 2,100 identity switches. | 57 sequences and 733,002 ground-truth-matched input boxes. Association-only, not end-to-end MOT. |
| Historical OSNet/ByteTrack sweep | Fine-tuned 50:50 spatial-to-appearance summary: 76.382% HOTA, 84.133% IDF1, 95.498% MOTA and 1,555 switches; postprocessed: 76.352%, 84.112%, 95.430% and 1,526. | Recovered run summaries on the training release with incomplete per-run provenance. Not comparable to the motion-only control. |
| OSNet ReID checkpoint | Stored rank-1: 0.8707483. | Checkpoint metadata only. Games 4, 6 and 9 overlap the historical fitting and validation sides. |
| Four-head foul replay | 0.6694 balanced accuracy, 0.5550 macro F1 and 0.7093 ROC-AUC; no-foul recall 20/34. | 411 incidents, 377 foul and 34 no-foul; 94 fouls missed. Prevalence 91.7%; no independent calibration or paired VARS evaluation. |
| Jersey baseline and development refits | Baseline: five frames 21.03% accuracy, 70.30% coverage, 48.7-ms median; full tracklet 20.98%, 71.75%, 3,354-ms median. Development colour refit: 178/950 top-1 and 66/475 unfamiliar-kit tracks. | Separate studies and cohorts. The baseline missed accuracy/coverage criteria; the refits missed the registered unfamiliar-kit target of 75/475. |
| Calibration and movement checks | Synthetic four-point holdout: median 0.175 m, p95 0.403 m over 300 generated points. Synthetic 29.97-fps movement estimate: 17.96 km/h for an 18.0-km/h truth. | Engineering checks on known generated data only; no real-pitch or match-analytics accuracy claim. |
| Compute | 51.14 ms/image detector inference; 0.849 ms/frame motion-only tracker update; 3,354 to 48.7 ms median for the five-frame jersey policy. | Different machines, components, workloads and timing boundaries; do not combine into a system speed estimate. |

The recovered tracking sweeps and the foul ROC curve are shown below. The first is historical association evidence; the second is a validation replay on the imbalanced incident cohort.

![Historical ByteTrack appearance-weight and postprocessing sweeps.](../../results/tracking-audit-001/historical-sweep.png)

*Historical tracker summaries with incomplete provenance; not a controlled comparison or independent test.*

![ROC curve for the four-head foul ensemble on the accepted validation replay.](../../results/validation-analysis-001/roc.png)

*Incident-level validation replay; ROC-AUC 0.7093 does not establish performance on new matches.*

The focused jersey study and its figures are reported separately in the [companion manuscript](jersey-cross-match.md). No component scores in this table are pooled or treated as a joint end-to-end evaluation.

## 7. Discussion

The evidence supports a component-level research programme, not one validated football-understanding system. The motion-only control provides a useful association reference precisely because it removes image detection and appearance; that same design limits what it says about broadcast footage. The historical OSNet sweeps show promising metrics in the recovered summaries, but split leakage and missing per-run inputs prevent a causal or match-independent claim. ReID’s most important current result is therefore an evidence limitation: the stored rank-1 value and historical tracking totals do not substitute for a clean, match-disjoint retrieval test.

Foul recognition has a separate limitation. The accepted replay has a large majority class, and no-foul recall is 20/34. View-count strata are not paired, so they cannot show how much a second or third view adds for the same incident. These results justify a paired evaluation, not a product claim. The Lab intentionally does not include that foul model; its current role is to inspect video-pipeline records and demonstrate calibration and analytics behavior.

The synthetic checks are useful for catching implementation errors—such as assuming the wrong frame rate, mishandling a discontinuity or trusting unsupported pitch projections—but their generated geometry and noise cannot represent all broadcast conditions. The same restraint applies to compute: component timings identify bottlenecks worth measuring, but their timing boundaries differ and cannot be summed into end-to-end throughput.

Finally, the literature already contains soccer-specific identity cue fusion, hierarchical tracklet linking, game-state reconstruction and multi-view foul recognition [5–7]. The repository’s defensible contribution is careful recovery, provenance analysis, scoped replays, a controlled association baseline, negative-result reporting and an inspectable local tool. A novel method or comparative advantage has not been established.

## 8. Limitations

The detector validation partition has no verified match grouping and its test split has not been evaluated. The controlled tracker receives exact ground-truth boxes. Historical tracking inputs, frame coverage and evaluation details are incomplete; the OSNet split contains all three source games on both sides and permits same-track query/gallery retrieval. The foul cohort is small and imbalanced, and predictions are not calibrated on an independent cohort. The jersey baseline and refits have different populations, endpoints and evidence status.

Camera compensation, pitch calibration, movement, sprints and ball control have no real-footage accuracy evaluation. Residuals measure consistency rather than physical accuracy; an exact four-point fit hides errors by construction. In the Lab, measurements outside landmark support or across uncalibrated shots are withheld. Foot contact and airborne-ball projection, unmodeled camera/background motion, variable-frame-rate handling and unvalidated thresholds add further uncertainty [18, 20].

The provenance of candidate real clips and permission to process or publish them are not established. No frame or output derived from those clips is included here. Model weights, source data and per-frame predictions are private or restricted. The repository has no general code licence, and the Lab’s third-party terms require review before redistribution [17, 18]. The local service is unauthenticated and is not hardened for network exposure.

## 9. Future work

1. **End-to-end tracking:** use authorized video with match identifiers; freeze hashes for images, annotations and detections; compare motion, HSV and verified OSNet embeddings on identical detections; then evaluate an independently generated detector arm. Report HOTA, DetA, AssA, IDF1, switches, fragments, per-match variation and stage-specific runtime.
2. **Match-disjoint ReID:** define physical identity and camera separation, split by match before crop extraction, report retrieval rank-1/rank-5 and mAP separately from tracking IDF1, and verify exact checkpoint loading without fallbacks.
3. **Multi-view foul evaluation:** pair VARS and the local binary ensemble on the same authorized incident IDs and compatible labels. Predefine thresholds and metrics, preserve no-foul cases, calibrate only on a separate development cohort, and avoid causal view-count claims without within-incident view subsets.
4. **Spatial validation:** collect independent image-to-pitch reference points and synchronized camera-motion ground truth from authorized footage. Report errors by shot, visibility, calibration coverage and uncertainty; validate timestamp, gap and sprint behavior against annotated trajectories.
5. **Budgeted system evaluation:** on the same machine and match set, measure decode, detector, embedding, association, calibration, analytics and export costs separately; include peak memory, coverage and failure rates. Only after component gates pass should an integrated score be estimated.

These are proposed studies, not completed experiments. Their split and comparison requirements are consistent with the project’s [literature review][19] and existing [tracking protocols][12].

## 10. Conclusion

Foulpraisal Research covers detection, tracking, ReID, multi-view foul recognition, jersey reading and calibrated spatial analysis. The strongest controlled tracking evidence is an association-only ByteTrack baseline on ground-truth boxes; the historical OSNet sweeps and foul replay are informative but have material generalization and cohort limitations. The Research Lab makes a subset of the pipeline inspectable and checks geometry and movement against synthetic truth, while keeping the foul model separate. The current evidence does not establish a robust, resource-efficient end-to-end system. It does establish a specific, auditable set of component results, negative findings and experiments needed to test that broader goal.

## References

### Related work

1. A. Cioppa et al., “SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos,” *CVPR Workshops*, 2022. [Paper](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/html/Cioppa_SoccerNet-Tracking_Multiple_Object_Tracking_Dataset_and_Benchmark_in_Soccer_Videos_CVPRW_2022_paper.html) · [Official split](https://github.com/SoccerNet/sn-tracking).
2. Y. Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” *ECCV*, 2022. [Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf).
3. J. Luiten et al., “HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking,” *International Journal of Computer Vision*, 129, 2021. [DOI](https://doi.org/10.1007/s11263-020-01375-2).
4. K. Zhou et al., “Omni-Scale Feature Learning for Person Re-Identification,” *ICCV*, 2019. [Paper](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.pdf).
5. Q. Hu et al., “A Cue-Level Fusion Framework for Robust Soccer Player Tracking: Integrating Appearance, Motion, and Geometric Cues for Adaptive Tracklet Linking,” *Journal of Imaging*, 2026. [DOI](https://doi.org/10.3390/jimaging12100512).
6. V. Somers et al., “SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification on a Minimap,” *CVPR Workshops*, 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Somers_SoccerNet_Game_State_Reconstruction_End-to-End_Athlete_Tracking_and_Identification_on_CVPRW_2024_paper.pdf).
7. J. Held et al., “VARS: Video Assistant Referee System for Automated Soccer Decision Making from Multiple Views,” *CVPR Workshops*, 2023. [Paper](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/papers/Held_VARS_Video_Assistant_Referee_System_for_Automated_Soccer_Decision_Making_CVPRW_2023_paper.pdf).
8. R. Vandeghen, A. Cioppa and M. Van Droogenbroeck, “Semi-Supervised Training to Improve Player and Ball Detection in Soccer,” *CVPR Workshops*, 2022. [Paper](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/html/Vandeghen_Semi-Supervised_Training_To_Improve_Player_and_Ball_Detection_in_Soccer_CVPRW_2022_paper.html).
9. M. Koshkina and J. H. Elder, “A General Framework for Jersey Number Recognition in Sports Video,” *CVPR Workshops*, 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Koshkina_A_General_Framework_for_Jersey_Number_Recognition_in_Sports_Video_CVPRW_2024_paper.pdf).
10. L. Grad, “Single-Stage Uncertainty-Aware Jersey Number Recognition in Soccer,” *CVPR Workshops*, 2025. [Paper](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.html).

### Repository evidence

11. [Object detection audit and validation replay](../detection-audit.md).
12. [Tracking and ReID audit, historical results and controlled study design](../tracking-reid-audit.md).
13. [ByteTrack motion-only control](../../experiments/motion-control-002.md).
14. [Validation predictions, confidence and foul errors](../../experiments/validation-analysis-001.md).
15. [Jersey independent baseline results](../../experiments/jersey-independent-001/results.md).
16. [Jersey colour-augmentation results](../../experiments/jersey-colour-001/results.md).
17. [Research Lab architecture and interface](../../lab/README.md).
18. [Research Lab limitations and footage provenance](../../lab/LIMITATIONS.md) · [Footage record](../../lab/FOOTAGE.md).
19. [Literature matrix and comparison implications](../literature-matrix.md).
20. [Synthetic calibration results](../../lab/baseline/results/calibration-before-after.json) · [Synthetic movement results](../../lab/baseline/results/movement-before-after.json).
21. [Companion jersey-recognition manuscript](jersey-cross-match.md).
