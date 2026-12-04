# Resource-Efficient and Robust Deep Learning for Video Action Recognition

Foulpraisal Research is an independent, ongoing computer vision project. It asks how resource-efficient video architectures and class-aware learning strategies affect recognition of rare actions under difficult recording conditions. The first domain is binary foul recognition from multiple camera views of a SoccerNet football incident. The incident is the unit of prediction. Its camera views provide complementary evidence.

## Current evidence

Phase 1 audited the original implementation at commit `add04ea2852cb462e064c3cb51e3edb79fde5ca7` and a separately available local AI directory. Four V7c head checkpoints and their training and validation feature caches survive locally. The two historical validation scores of 53.7% and 68.9% balanced accuracy were computed on different sets of incidents. The documented epoch-31 single-head result has a separate provenance problem. No model performance has been independently reproduced here. [Technical audit](docs/audit.md)

## Research approach

First recover incident identity, preprocessing and model provenance. Then compare a frozen R(2+1)D encoder with one head against the same encoder with four heads on identical incidents. Report class-specific performance alongside the cost of processing an entire incident. Subsequent experiments will vary loss, sampling and temporal architecture under controlled conditions. [Development roadmap and experimental protocol](ROADMAP.md)

This documentation-only foundation includes a [machine-readable recovery inventory](docs/recovery.json). Paths in that inventory refer to a separate AI archive. The repository contains no footage or weights and requires no software installation to inspect. [Audited upstream tree](https://github.com/crestadev/Foulpraisal/tree/add04ea2852cb462e064c3cb51e3edb79fde5ca7)
