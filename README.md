# Robust and Resource-Efficient Computer Vision for Player Tracking, Identity Preservation and Action Recognition in Sports Videos

Foulpraisal Research studies how reliably football video systems detect objects, preserve player identities and recognize actions on a limited compute budget. Each experiment identifies its unit of evaluation, inputs, split and runtime boundary. The first study reconstructs binary foul decisions from multiple camera views of an incident.

## Current evidence

| Study | Completed evidence | Open question |
|---|---|---|
| Detection | Replayed the frozen four-class YOLO26s on 38 validation images and 905 boxes. Overall mAP50–95 was 0.599. [Detection audit](docs/detection-audit.md) | Match-disjoint small-object recall and downstream detection losses. |
| Tracking | Audited 733,002 anonymous boxes. A fresh motion-only control on 57 sequences reached 72.67% HOTA and 78.91% IDF1. [Motion control](experiments/motion-control-002.md) | Matched appearance comparisons and end-to-end performance with detector errors. |
| Player re-identification | Recovered the OSNet checkpoint and found all three source games on both sides of the default sequence split. Historical appearance sweeps are documented. [Tracking and ReID audit](docs/tracking-reid-audit.md) | Independent retrieval and tracking on unseen games. |
| Jersey recognition | On two unseen matches with unreadable numbers, five uniform frames scored 21.03% accuracy in 48.7 ms and full tracklets scored 20.98% in 3,354 ms. Five-frame coverage was 70.30%. A development-only diagnosis on a third match found the correct number ranked first on 120 of 321 known tracklets before any threshold. [Independent study](experiments/jersey-independent-001/results.md) · [Game 8 diagnosis](experiments/jersey-game8-diagnosis-001/results.md) · [Earlier recovery](docs/jersey-audit.md) | Independent validation of jersey reading across newly authorized matches, kits and numbers. |
| Foul recognition | Verified the accepted 411-incident V7c replay, uncertainty and class-specific errors. [Validation analysis](experiments/validation-analysis-001.md) | Same-incident VARS scores await authorized videos and annotations. |

Across three held-out development matches, the whole-number head read 152/950 known jerseys, the digit head 172/950 and the colour-augmented digit head 178/950. Stronger colour augmentation improved unseen-kit accuracy from 51/475 to 66/475, short of the registered 75, and all three models scored 0/181 on unseen numbers. The next scientific milestone requires new matches. [Three-model comparison](experiments/jersey-colour-001/results.md) · [Digit head](experiments/jersey-digit-001/results.md) · [Match-held-out refits](experiments/jersey-lomo-001/results.md) · [Game 8 diagnosis](experiments/jersey-game8-diagnosis-001/results.md) · [Roadmap](ROADMAP.md)

## Multi-view foul recognition

The first validation replay scored all 411 incidents in the recovered manifest using four V7c heads and cached clip features. Balanced accuracy was 66.94% and no-foul recall was 20/34. This is a manifest-based reconstruction. The historical VARS comparison used different incident sets. A paired raw-video evaluation remains open. [Replay record](experiments/validation-replay-001.md) · [Technical audit](docs/audit.md)

## Research approach

### Completed validation work

| Question | Evidence |
|---|---|
| Can the accepted predictions be recovered and checked? | [Tagged reference and private archive verification](docs/reference-preservation.md) |
| Why did some view configurations fail? | [Dtype regression and full replay parity](docs/replay-dtype.md) |
| Which incidents and classes were difficult? | [Classification report, figures, confidence, view counts, head disagreement and exploratory thresholds](experiments/validation-analysis-001.md) |
| How uncertain are the estimates? | [Class-stratified incident bootstrap](docs/validation_uncertainty.md) |

### Pending paired evaluation

Does V7c outperform VARS on the same 411 incidents? The official VARS model and checkpoint passed a synthetic-video smoke test. The evaluation requires authorized footage and annotations before it can report a paired result. Both models must score every reference incident under the same binary label mapping. [Paired evaluation protocol](docs/vars-protocol.md) · [Development roadmap](ROADMAP.md)

The [recovery inventory](docs/recovery.json) and [replay script](scripts/replay_validation.py) refer to a separate private AI archive. The repository includes the experimental protocol and aggregate findings. [Audited upstream tree](https://github.com/crestadev/Foulpraisal/tree/add04ea2852cb462e064c3cb51e3edb79fde5ca7)

## Reproduce the checks

In an activated Python 3.12 environment, install the CPU wheel pair and the direct dependencies below. Run the automated suite from the repository root. The reference verification command additionally requires the private run directory and its sealed archive on the research machine.

```sh
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/verify_reference.py
```
