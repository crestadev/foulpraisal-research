# Resource-Efficient and Robust Deep Learning for Video Action Recognition

Foulpraisal Research is an independent, ongoing computer vision project. It asks how resource-efficient video architectures and class-aware learning strategies affect recognition of rare actions under difficult recording conditions. The first domain is binary foul recognition from multiple camera views of a SoccerNet football incident. The incident is the unit of prediction. Its camera views provide complementary evidence.

## Current evidence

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
