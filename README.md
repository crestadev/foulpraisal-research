# Foulpraisal Research

A research portfolio on identifying players, following them across frames and interpreting incidents in football video. Each study records which matches a model encountered, what counted as a correct answer, and where measurement began and ended.

## Flagship study · Football jersey number recognition

**Beyond Within-Match Accuracy** asks whether a reader that recognizes players' numbers in one fixture can do the same in another. On the same-match holdouts, three fitting recipes read about 95% of known jerseys. On 950 tracklets from held-out development matches, the whole-number head read 152, the digit head 172 and the colour-augmented digit head 178. The last six additional readings comprised 61 gains and 55 losses. [Preliminary manuscript](docs/manuscripts/jersey-cross-match.md) · [Three-model report](experiments/jersey-colour-001/results.md)

![Five-frame jersey number accuracy for the three models, by held-out development match and by kit and number exposure.](results/jersey-colour-001/comparison.png)

| Study | Finding | Record |
|---|---|---|
| Independent historical baseline · games 7 and 11 | Five uniform frames reduced median crop-to-decision time from 3,354 to 48.7 ms. Decision coverage was 70.30% and the two-point accuracy non-inferiority criterion was missed. | [Accuracy, timing and uncertainty](experiments/jersey-independent-001/results.md) |
| Failure diagnosis · reserved game 8 | The frozen reader ranked 120/321 known numbers first. Its decision thresholds suppressed 58 of those correct candidates. | [Calibration, errors and blinded crop review](experiments/jersey-game8-diagnosis-001/results.md) |
| Matched model comparison · games 4, 6 and 9 | Stronger colour augmentation read 66/475 unfamiliar-kit tracks with fitted numbers, below the registered 75. All models scored 0/181 on unseen numbers. | [Whole-number refits](experiments/jersey-lomo-001/results.md) · [Digit head](experiments/jersey-digit-001/results.md) · [Colour augmentation](experiments/jersey-colour-001/results.md) |
| Prospective research | Independent validation of the three recipes awaits fresh authorized matches. The checkpoint selection and scoring rules are frozen. A minimal seed study is planned. | [External validation protocol](experiments/jersey-external-001/protocol.md) · [Seed plan](experiments/jersey-seeds-001/plan.md) |

<details>
<summary>How the five-frame reader works</summary>

![Player crops go through uniform sampling, EfficientNet-B0 and a whole-number or digit head. Frame probabilities are averaged before a tracklet decision.](docs/figures/jersey-reader.svg)

The digit variants share an inference path. Their colour transforms differ during fitting. The comparison scores number rank on known tracks. The historical baseline also scores explicit unreadable decisions and abstentions.

</details>

## Five research streams

| Stream | Completed evidence | Open question |
|---|---|---|
| Object detection | A frozen four-class YOLO26s scored 0.599 mAP50–95 on 38 validation images with 905 boxes. [Detection audit](docs/detection-audit.md) | How does small-object recall transfer to verified unseen matches? |
| Multi-object tracking | A motion-only control using supplied boxes reached 72.67% HOTA and 78.91% IDF1 across 57 sequences. [Tracking experiment](experiments/motion-control-002.md) | How much identity accuracy is lost with detector errors? |
| Player re-identification | The OSNet audit found all three source games on both sides of the historical sequence split. [ReID provenance](docs/tracking-reid-audit.md) | How well does appearance preserve identity on independently sourced matches? |
| Jersey recognition | Completed the independent baseline, development diagnosis and three-model comparison. [Manuscript](docs/manuscripts/jersey-cross-match.md) | Do the exposure effects persist across fresh matches and fitting seeds? |
| Multi-view foul recognition | The frozen V7c replay covered 411 incidents. Balanced accuracy was 66.94%, with 20/34 no-foul incidents recognized. [Replay analysis](experiments/validation-analysis-001.md) | Does VARS change the paired outcomes on those same 411 IDs? Authorized footage and annotations are pending. [Paired protocol](docs/vars-protocol.md) |

## Reproducibility and access

The repository contains [experimental protocols and reports](experiments), [public aggregates and figures](results) and [evaluation scripts](scripts). Licensed images, weights and private prediction files remain on the research workstation. The roadmap records completed and planned studies across the five streams. [Roadmap](ROADMAP.md) · [Literature matrix](docs/literature-matrix.md) · [Research priorities](docs/research-priorities.md)

Check the external protocol against the published checkpoint hashes and study records from a clean checkout, using Python's standard library.

```sh
python -m unittest discover -s tests -p "test_jersey_external_protocol.py" -v
```

With the existing Python 3.12 research environment, run `python -m unittest discover -s tests -v` for the full suite. The sealed foul-replay verifier additionally needs the private archive. [Pinned dependencies](requirements.txt) · [Recovery inventory](docs/recovery.json) · [Reference preservation](docs/reference-preservation.md) · [Dtype regression](docs/replay-dtype.md) · [Incident uncertainty](docs/validation_uncertainty.md)
