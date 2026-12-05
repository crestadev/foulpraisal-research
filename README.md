# Foulpraisal Research

Foulpraisal Research studies how reliably computer vision systems can follow players through football broadcast video and interpret what they do. Five problems are treated as connected research streams: detecting players and the ball, tracking them, re-identifying them after they leave view, reading their shirt numbers, and judging fouls from several camera angles. Each is studied with attention to computing cost and to whether results hold on matches the model was not fitted on. For several streams that match independence is not yet verified, and the sections below say so.

The project began as a reconstruction of an earlier football analysis application. Much of the early work therefore consisted of recovering models, checking how they had been evaluated and replacing weak evaluations with controlled ones. That history explains the emphasis here on provenance, registered protocols and results that did not meet their criteria.

## Key results

| Stream | Principal result | Evidence status |
|---|---|---|
| Detection | 0.599 mAP50–95 on 38 validation images (905 boxes) | Recovered model. Match independence of the images is unverified. |
| Tracking | Fine-tuned OSNet appearance with ByteTrack, historical sweep: 76.38% HOTA, 84.13% IDF1 and 1,555 identity switches. With postprocessing: 76.35% HOTA, 84.11% IDF1 and 1,526 switches. | Recovered results on the 57-sequence training release. Not match-independent, and the inputs are not fully reproducible. |
| Re-identification | Fine-tuned OSNet x0.25 checkpoint recovered with a recorded SHA-256. At 60:40 weighting, fine-tuning gave 213 fewer identity switches and 2.5 points higher IDF1 than the pretrained network. | Games 4, 6 and 9 occur on both sides of the historical split. |
| Jersey numbers | About 95% of tracklets read in a match seen in fitting, 16–19% in a held-out match | Development evidence. Independent validation is outstanding. |
| Foul recognition | 66.94% balanced accuracy and ROC-AUC 0.7093 on 411 validation incidents | Paired VARS comparison blocked on video access. |

The tracking figures come from the historical experiments recovered from the original application. A new motion-only control on the same supplied boxes reached 72.67% HOTA, 78.91% IDF1 and 2,100 switches. The two are not directly comparable, for the reasons given under [Tracking and re-identification](#tracking-and-re-identification).

## Research streams

| Stream | What has been established | What is open |
|---|---|---|
| Object detection | A recovered four-class YOLO26s scored 0.599 mAP50–95 on 38 validation images with 905 boxes. Whether those images come from matches outside the fitting data is unverified. [Audit](docs/detection-audit.md) | Small-object recall, and how detector errors propagate to tracking. |
| Multi-object tracking | The historical sweep reached 76.38% HOTA and 84.13% IDF1 with fine-tuned appearance at 50:50 weighting. A motion-only ByteTrack control on the supplied boxes of 57 sequences reached 72.67% HOTA, 78.91% IDF1 and 2,100 identity switches. The supplied boxes match the ground truth. [Audit](docs/tracking-reid-audit.md) · [Control](experiments/motion-control-002.md) | Controlled comparisons of motion, colour and learned appearance, and tracking from detector output. |
| Player re-identification | The OSNet checkpoint was recovered. All three source games appear on both sides of the historical train and test split, so the earlier appearance comparisons cannot be read as match-independent. [Audit](docs/tracking-reid-audit.md) | A match-disjoint reproduction of the appearance comparisons. |
| Jersey number recognition | A focused preliminary investigation of cross-match generalisation, summarised below. | Validation on newly authorised matches. |
| Multi-view foul recognition | The recovered four-head V7c ensemble scored a balanced accuracy of 66.94% and an ROC-AUC of 0.7093 on 411 validation incidents, after a historical dtype error was found and corrected. No-foul recall was 20 of 34. [Analysis](experiments/validation-analysis-001.md) | A paired comparison with VARS on the same 411 incidents, which needs authorised video and annotations. [Protocol](docs/vars-protocol.md) |

The streams are evaluated separately. Their intended relationship is shown below, but no joint evaluation of detection, tracking and identity has been run.

```mermaid
flowchart LR
    V[Broadcast video] --> D[Detection]
    D --> T[Tracking]
    T --> R[Re-identification]
    T --> J[Jersey number recognition]
    R --> I[Player identity]
    J --> I
    V --> F[Multi-view foul recognition]
```

## Tracking and re-identification

Tracking follows each player through a sequence, and re-identification supplies the appearance evidence that keeps identities apart when players cross or leave view. Detections are associated by a Kalman-filtered ByteTrack tracker whose matching cost combines box overlap with the cosine distance between OSNet x0.25 embeddings, optionally followed by a postprocessing step that links nearby tracklets and interpolates short gaps. The embedding network was fitted by metric learning on crops from the SoccerNet tracking training release.

| Recovered configuration | HOTA (%) | IDF1 (%) | ID switches |
|---|---:|---:|---:|
| HSV colour baseline | 21.24 | 22.12 | 52,701 |
| Pretrained OSNet, 60:40 | 73.99 | 81.13 | 1,840 |
| Fine-tuned OSNet, 60:40 | 75.99 | 83.65 | 1,627 |
| Fine-tuned OSNet, 50:50 | 76.38 | 84.13 | 1,555 |
| Fine-tuned OSNet, 50:50, postprocessed | 76.35 | 84.11 | 1,526 |

Fine-tuning reduced identity switches by 213 at 60:40 weighting, and postprocessing removed a further 29 at 50:50 while slightly lowering HOTA, IDF1 and MOTA. [Full sweep and arithmetic checks](docs/tracking-reid-audit.md)

These figures should be read with their limitations. They were recovered from summaries of runs whose input digests, frame coverage and evaluator version are missing, and the arithmetic check establishes consistency with the training release but not that the same inputs were used. All three games occur on both sides of the re-identification fitting split, and the 57-sequence score includes every fitting sequence, so the results measure performance on data the embedding network has seen. The weights were also compared on that same release. The difference between the colour baseline and learned appearance cannot be attributed to appearance alone, and the totals cannot be pooled with a new run. The colour baseline's false-positive and false-negative counts are missing. The evaluation used supplied ground-truth boxes, so it excludes detector errors.

The controlled follow-up so far is a motion-only control that separates the tracker from appearance. A match-disjoint comparison of motion, colour and learned appearance, with embeddings cached per box and loading failures made explicit, is the next tracking study. [Control](experiments/motion-control-002.md) · [Study design](docs/tracking-reid-audit.md#controlled-studies)

## Research Lab

The [`lab`](lab) folder holds the Foulpraisal Research Lab, a local demonstration application. It runs detection, tracking, appearance matching, camera compensation, pitch calibration, movement statistics and advisory jersey reading on one computer, shows the speed and distance of each player on an annotated video, and keeps the raw output of every stage inspectable. It is built on the corrected components from the studies here.

The Lab is a demonstration, not a result. The findings of this project are the audits, experiments and reports listed in the other sections, and the Lab does not add to or replace them. Its quantitative checks use generated scenes with known truth, its jersey readers keep the limits described below, and its calibration and camera compensation have not been validated on real footage. The Lab's calibration test suite also has unresolved failures, recorded in its documentation. [Lab documentation](lab/README.md) · [Limitations](lab/LIMITATIONS.md)

<img src="lab/baseline/results/screenshots/04-analytics.png" alt="Analytics view of the Research Lab for a generated demonstration scene" width="640">

The screenshot shows a generated scene with scripted detections. No footage or image derived from footage is published.

## Jersey number recognition: a preliminary investigation

The central question of this investigation is whether a model that reads shirt numbers well in one match can do so in another. A jersey reader here takes cropped tracklets of a player, samples up to five frames, scores each with an EfficientNet-B0 and averages the probabilities into one decision. It builds on the tracklets produced by the tracking stream, and it has so far been tested on supplied crops only.

<img src="docs/figures/jersey-reader.svg" alt="Player crops pass through uniform frame sampling, an EfficientNet-B0 backbone and a whole-number or digit head. Frame probabilities are averaged into one tracklet decision." width="760">

The first study tested the recovered reader on two held-out matches. Five frames cut median crop-to-decision time on a CPU from 3,354 ms to 48.7 ms, but accuracy and coverage fell short of the registered criteria. [Report](experiments/jersey-independent-001/results.md) A diagnosis on a reserved third match showed why. The correct number was ranked first on 120 of 321 readable tracklets, so the decision thresholds were not the main problem. They did suppress 58 correct candidates, and confidence separated unreadable tracklets from misread ones only weakly. [Report](experiments/jersey-game8-diagnosis-001/results.md)

The next step was to refit the historical recipe three times from ImageNet weights, each time holding out one of the three matches in the original training release, and then to change one component at a time.

![Five-frame top-1 accuracy of three jersey readers by held-out match and by exposure of the kit and number in fitting.](results/jersey-colour-001/comparison.png)

All three readers identified about 95% of tracklets from a match they had been fitted on and 16–19% of tracklets from a held-out match. Replacing the 100-way output with separate tens and units predictions raised held-out accuracy from 152 to 172 of 950 tracklets, short of the registered five-point improvement. Stronger colour augmentation raised it to 178 and read 66 of 475 tracklets in an unseen kit against a registered target of 75. The paired gain was 61 tracklets against 55 losses. None of the readers ranked an absent number first on any of 181 opportunities. Accuracy depended heavily on whether the same kit and number had been seen together in fitting. [Whole-number refits](experiments/jersey-lomo-001/results.md) · [Digit head](experiments/jersey-digit-001/results.md) · [Colour augmentation](experiments/jersey-colour-001/results.md)

These three matches belong to the release the original classifier was fitted on, so this is development evidence, not independent validation. A frozen protocol for the independent test fixes the checkpoints, decision rules and paired endpoints before any new match is scored. [Protocol](experiments/jersey-external-001/protocol.md)

## Manuscript

A preliminary manuscript, *Beyond Within-Match Accuracy*, reports this investigation: the baseline study, the diagnosis and the three-model comparison. It covers the jersey stream only. It is a working draft and has not been peer reviewed. [Read the manuscript](docs/manuscripts/jersey-cross-match.md)

## Computational efficiency

Reading fewer frames is the main saving found so far. Five uniform frames needed 640 JPEG reads in place of 62,983 for the 128 tracklets of the independent study, which is where the 3,354 ms to 48.7 ms reduction comes from. A serial confidence stop that ended reading early saved only 3.1% of median time against a 20% target. Of the refits, the digit head has 102,480 fewer parameters than the whole-number head, but fitting took 88.7 minutes against 64.7 on one laptop GPU. Because the runs shared a machine, that difference should not be attributed to the method. Inference latency of the refits has not been measured.

![Weighted accuracy, coverage and unreadable recall of the historical reader beside its measured service time for one, five and all frames.](results/jersey-independent-001/accuracy-and-latency.png)

## Limitations

The refit comparisons use three matches, six squads and one fitting seed per recipe, and tracklets from the same player are correlated. They are reported as counts without intervals. Kit exposure was assessed by eye on sampled crops, and its overlap with player identity cannot be separated here. Every jersey experiment starts from supplied crops, so errors from upstream detection and tracking are not included. The historical tracking and re-identification results come from the training release the embedding network was fitted on and are not match-independent. The detection validation images have no verified match grouping. The VARS comparison is blocked on video access. Source footage, model weights and per-tracklet predictions are licensed or private and are not published. The repository has no licence file yet, and the Research Lab depends on components whose terms are still to be resolved ([notices](lab/README.md#third-party-notices-and-licensing)).

## Next steps

The main outstanding tests are a match-disjoint comparison of motion, colour and learned appearance for tracking, and independent validation of the jersey readers on newly authorised matches. A small repetition of the colour comparison with different seeds would show how much of its six-reading gain is training noise. [Seed plan](experiments/jersey-seeds-001/plan.md) After those, the roadmap lists a learned readability output and the paired VARS evaluation. [Roadmap](ROADMAP.md)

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
