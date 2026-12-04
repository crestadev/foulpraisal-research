# Resource-Efficient and Robust Deep Learning for Video Action Recognition

Foulpraisal Research is an independent, ongoing computer vision project. It asks how resource-efficient video architectures and class-aware learning strategies affect recognition of rare actions under difficult recording conditions. The first domain is binary foul recognition from multiple camera views of a SoccerNet football incident. The incident is the unit of prediction. Its camera views provide complementary evidence.

## Current evidence

The first validation replay scored all 411 incidents in the recovered manifest using four V7c heads and cached clip features. Balanced accuracy was 66.94% and no-foul recall was 20/34. This is a manifest-based reconstruction. The historical VARS comparison used different incident sets. A paired raw-video evaluation remains open. [Replay record](experiments/validation-replay-001.md) · [Technical audit](docs/audit.md)

## Research approach

First recover incident identity, preprocessing and model provenance. Then compare a frozen R(2+1)D encoder with one head against the same encoder with four heads on identical incidents. Report class-specific performance alongside the cost of processing an entire incident. Subsequent experiments will vary loss, sampling and temporal architecture under controlled conditions. [Development roadmap and experimental protocol](ROADMAP.md)

The [recovery inventory](docs/recovery.json) and [replay script](scripts/replay_validation.py) refer to a separate private AI archive. The repository includes the experimental protocol and aggregate findings. [Audited upstream tree](https://github.com/crestadev/Foulpraisal/tree/add04ea2852cb462e064c3cb51e3edb79fde5ca7)
