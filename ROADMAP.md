# Roadmap

This document lists the research that remains. Completed work is described in the [README](README.md), the [manuscript](docs/manuscripts/jersey-cross-match.md) and the reports in [experiments](experiments). The state below is as of 5 December 2026.

## Jersey number recognition

1. **Independent validation.** The [external protocol](experiments/jersey-external-001/protocol.md) fixes the nine development checkpoints, the two historical decision policies, the paired endpoints and the match-level uncertainty before any new match is scored. It cannot start until further matches are authorised. Games 7 and 11, scored once in the baseline study, and game 8, used for development, are not available for tuning.
2. **Seed variability.** The colour-augmentation gain is six readings out of 950 from one fitting seed. The [seed plan](experiments/jersey-seeds-001/plan.md) specifies two further paired seeds, twelve fits and about five hours of GPU time. No further augmentation variants are planned before that is known.
3. **Readability.** The refits scored unreadable tracklets and their outputs were saved, but no readability result has been reported. A learned readable or unreadable output could be compared with the confidence rule on those saved outputs without new fitting.
4. **Efficiency of the refits.** Per-tracklet latency for the digit-head models has not been measured. Frame budgets of one, five and all frames, legibility-aware selection and early stopping should be revisited once the number representation improves, counting the cost of frame selection and separating offline sampling from causal online use.

## Detection

Freeze the recovered YOLO26s, its image size and class mapping, and evaluate on match-disjoint images with verified provenance. Report recall by class and box area before changing the detector. The current validation set has only 35 balls and no verified match grouping. [Audit](docs/detection-audit.md)

## Tracking and re-identification

1. Compare, on identical boxes and pixels, upstream motion, local motion, colour histograms, a pretrained OSNet, a fine-tuned OSNet and postprocessing, using match-disjoint sequences. Then repeat with detector output.
2. Measure retrieval and tracking separately. The recovered retrieval split uses crops from the same track, and the historical sequence split shares source games, so neither supports match-independent claims. [Audit](docs/tracking-reid-audit.md)
3. Per-run provenance of historical appearance results is incomplete. Box identity, split overlap and one run's metric arithmetic are verified.

A joint evaluation of identity fusion, which adds team colour and jersey evidence to association, would only be worthwhile after these baselines. It needs a count of identity switches both introduced and recovered, since numbers recur on opposing teams.

## Multi-view foul recognition

The V7c validation replay is sealed and analysed. The remaining work is as follows.

1. **Paired comparison with VARS** on the same 411 incidents under one binary label mapping. Both models must score every incident, and missing scores block the comparison. This needs authorised validation video and annotations. [Protocol](docs/vars-protocol.md)
2. **Incident manifest.** Record release, split, source match and time, view, clip checksum, label and exclusion reason. Group related views and replay segments and check for shared matches and near-duplicate clips across partitions.
3. **Raw-video parity.** Recompute features from representative clips, compare them with the cached ones and log tolerance and platform.
4. **Controlled experiments** on frozen features, one change at a time: single head against the four-head ensemble, loss function, class weighting, sampling and fusion. Measure parameters, memory, throughput and latency.
5. **Robustness.** Repeat comparisons across seeds, bootstrap by match, stratify by view and ambiguity, and degrade held-out clips with blur, compression and lighting changes.
6. **Fresh evaluation.** Historical seed scripts examined the original test set, so a strong generalisation claim needs a new match or competition cohort. The planning targets of 75–80% balanced accuracy and 80% ROC-AUC should be revisited after a common-cohort baseline.

## Manuscripts

The jersey manuscript is a preliminary draft. It should be revised after independent validation and the seed study. A foul-recognition reproducibility study is a possible second paper once the paired comparison is available.
