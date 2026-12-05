# Weak number evidence, more than the thresholds, limits the frozen jersey reader on game 8

**Completed on 5 December 2026. Exploratory, development-only analysis.** On the reserved development match, the frozen EfficientNet-B0 ranked the labeled number first on **120 of 321** known-number tracklets (37.4%) from five uniform frames with no threshold applied. Every frame of every track raised this to 121. The historical 0.35/0.60 rule then suppressed 58 of those 120 correct candidates and scored **101 of 396** tracklets (25.5%). No threshold pair, temperature or readability rule fitted on game 8 met the earlier coverage floors. With the frozen number candidates and a perfect readability decision, whole-cohort accuracy could not exceed 195 of 396 (49.2%). [Design](design.md) · [Aggregate diagnostics](../../results/jersey-game8-diagnosis-001/diagnostics.json) · [Independent study](../jersey-independent-001/results.md)

These are within-game estimates from one match. Games 7 and 11 were not read, scored or used for any choice here. The registered criteria and results of the independent study are unchanged.

### What was analyzed

The capture covers the full source-verified game 8 roster: 19 sequences, 396 player and goalkeeper tracklets (321 known, 75 labeled unreadable) and 164,363 crops. Each crop has the classifier's 100 FP32 logits, its native size and two static image measurements. All 396 track transactions passed the roster, checkpoint, crop-hash and count checks before scoring. Game 8 is a census, so the counts below are unweighted. The capture, scoring and rule code are unchanged from handoff commit `0bb666d`, which predates the completed capture and this scoring. The figure script was run as found. The label-exposure readback was added after the scores were read and is marked supplementary.

Tracklets of one player in one match are not independent observations. The 321 known tracks carry 33 distinct numbers. Per-number and per-stratum counts therefore describe a small number of players and the kits of one match.

### Number evidence without thresholds

| Frames | Top-1, mean probability | Top-1, frame plurality | Top-3 | Top-5 | Top-10 | Any sampled frame correct |
|---|---:|---:|---:|---:|---:|---:|
| One midpoint | 103 (32.1%) | 103 (32.1%) | 138 (43.0%) | 156 (48.6%) | 190 (59.2%) | 103 (32.1%) |
| Five uniform | 120 (37.4%) | 115 (35.8%) | 143 (44.5%) | 168 (52.3%) | 209 (65.1%) | 145 (45.2%) |
| Full tracklet | 121 (37.7%) | 121 (37.7%) | 149 (46.4%) | 171 (53.3%) | 202 (62.9%) | 208 (64.8%) |

Counts are out of 321 known-number tracklets. The labeled number had a median rank of 5 among 100 classes at five frames, and a 75th-percentile rank of 22. Of 143,671 frames on known tracks, 46,072 (32.1%) had the track label as their top class. Frame labels state the track's number and do not certify visible digits in that frame.

Adding frames did not repair the number candidate. Going from five frames to an average of 448 per known track changed one top-1 decision. A correct frame winner appeared somewhere in 208 full tracks, yet pooling kept only 121. Mean probability and plurality disagreed on 40 five-frame tracks and five full tracks.

**Errors are concentrated by number.** Five numbers were read almost perfectly (9, 20, 25, 26 and 55: 73 of 77 tracks). Eight numbers with at least nine tracks each were never ranked first (5, 7, 15, 16, 33, 36, 50 and 93: 0 of 106). Wrong winners collapsed onto few classes. Number 22 won 42 known tracks and number 29 won 23, and neither appears among the game 8 labels. Number 50 was read as 22 on all 11 of its tracks, 4 as 29 on 15 of 19, and 14 as 11 on 16 of 32. Across 321 known tracks the classifier produced 25 distinct winners for 33 true numbers.

**Supplementary label exposure.** The classifier's historical fitting tracks contain 43 numbers. They include 27 of the 33 game 8 numbers, covering 314 of 321 known tracks. The seven tracks with unseen numbers were all wrong, so class absence accounts for at most seven of 201 wrong candidates. Fitting support did not separate success from failure. Numbers 33 and 36 each had 25 fitting tracks and scored 0 of 32 here, while 26 had 16 fitting tracks and scored 17 of 17. [Label exposure](../../results/jersey-game8-diagnosis-001/exposure.json)

### Where the historical rule loses decisions

| Five-frame outcome under 0.35/0.60 | Known, correct candidate (120) | Known, wrong candidate (201) | Labeled unreadable (75) |
|---|---:|---:|---:|
| Number issued (confidence ≥ 0.60) | 62 | 29 | 10 |
| Abstained (0.35 to 0.60) | 43 | 75 | 26 |
| Declared unreadable (< 0.35) | 15 | 97 | 39 |

The historical rule reached 63.6% decision coverage, 28.3% numeric coverage on known tracks, 52.0% unreadable recall and 40.1% selective accuracy. Its 295 errors divide into three groups:

- **201 (68%)** known tracks whose top candidate was already wrong. No threshold can recover these.
- **58 (20%)** known tracks whose correct candidate was abstained on or declared unreadable.
- **36 (12%)** unreadable tracks that were abstained on or given a number.

The index-zero class never won a five-frame decision and held at most 0.4% of pooled probability.

![Winner confidence by outcome, selective accuracy, number reliability and the threshold surface](../../results/jersey-game8-diagnosis-001/number-diagnostics.png)

### Calibration

| Pooled five-frame probabilities, 321 known tracks | NLL (nats) | Multiclass Brier | Mean winner confidence | ECE, ten bins |
|---|---:|---:|---:|---:|
| Raw | 3.270 | 0.824 | 0.465 | 0.100 |
| Single temperature, fitted out of fold | 3.182 | 0.816 | 0.324 | 0.070 |
| Logistic map of winner confidence, out of fold | n/a | n/a | n/a | 0.032 |

Raw winner confidence overstated the 37.4% top-1 accuracy by about nine points. The fitted temperatures ranged from 1.22 to 1.28 across the five blocked folds. Temperature preserves rank, so it left the 120 correct candidates unchanged. A one-parameter logistic map of winner confidence was close to calibrated. Miscalibration is real but modest, and recalibration cannot add correct numbers. An NLL of 3.27 nats compares with 4.61 for a uniform guess over 100 classes.

Rescaling without re-choosing the cutoffs was harmful. Temperature with the historical 0.35/0.60 cutoffs issued numbers on 16 known tracks and scored 70 of 396.

### Threshold sensitivity and candidate rules

Each track was scored by rules fitted on the other four contiguous sequence groups. Source time windows were checked for overlap across groups.

| Five-frame rule, out of fold | Correct / 396 | Decision coverage | Numeric coverage, known | Unreadable recall | Gains / losses vs historical |
|---|---:|---:|---:|---:|---:|
| Historical 0.35/0.60 (control) | 101 (25.5%) | 63.6% | 28.3% | 52.0% | n/a |
| Always issue the top number | 120 (30.3%) | 100% | 100% | 0% | 58 / 39 |
| Quality-weighted mean, historical cutoffs | 113 (28.5%) | 66.7% | 35.2% | 49.3% | 14 / 2 |
| Temperature, historical cutoffs | 70 (17.7%) | 69.2% | 5.0% | 77.3% | 19 / 50 |
| Fitted threshold pair | 142 (35.9%) | 100% | 70.1% | 44.0% | 47 / 6 |
| Confidence-only readability | 140 (35.4%) | 100% | 57.3% | 58.7% | 40 / 1 |
| Six-feature readability probe | 140 (35.4%) | 100% | 68.2% | 61.3% | 57 / 18 |
| Probe with 0.40/0.60 abstention band | 118 (29.8%) | 92.9% | 93.8% | 2.7% | 54 / 37 |

The floors carried over from the independent study are 90% decision coverage, 85% numeric coverage on known tracks and 50% unreadable recall. No rule met all three. Every fitted pair collapsed the abstention band (0.25 to 0.35 for both cutoffs), which removes abstention and trades readable coverage against unreadable recall along one axis. On the whole-game surface of 231 threshold pairs, none met the three floors even in sample. At 85% numeric coverage the best unreadable recall was 13.3%, and at 50% unreadable recall the best numeric coverage was 65.1%. The best in-sample pair (0.35/0.35) scored 144 of 396. [Threshold surface](../../results/jersey-game8-diagnosis-001/thresholds.csv)

Removing the abstention band recovers about 40 decisions on this match. That gain is a development estimate from the same game that chose it.

### Readability and abstention

The classifier was fitted only on known numbers and has no unreadable output. Its confidence barely distinguishes unreadable tracks from misread ones. Median winner confidence was 0.345 on unreadable tracks, 0.359 on known tracks with a wrong candidate and 0.604 on known tracks with a correct candidate.

| Unreadable score, out of fold | ROC-AUC | Average precision | ECE |
|---|---:|---:|---:|
| One minus winner confidence | 0.624 | 0.259 | 0.364 |
| Logistic on winner confidence | 0.579 | 0.221 | 0.022 |
| Six-feature probe (confidence, entropy, agreement, size, edge energy) | 0.673 | 0.321 | 0.080 |

Unreadable prevalence is 0.189. Low confidence mostly signals that the reader is wrong, which is a different event from the jersey being unreadable. A threshold on this confidence cannot serve both purposes.

![ROC, precision-recall and reliability for three unreadable scores](../../results/jersey-game8-diagnosis-001/readability-diagnostics.png)

### Temporal aggregation and crop measurements

Within five frames, the pooled winner matched a median of 80% of frame winners on correctly read tracks, 60% on misread tracks and 40% on unreadable tracks. Over full tracks, adjacent frames changed winner at a median rate of 11% on correct tracks and 30% on misread tracks, with a median of 10 and 12 distinct frame winners respectively. Misreads are unstable frame to frame, yet the pooled error is systematic and more frames do not remove it.

| Known tracks by tertile | Lowest | Middle | Highest |
|---|---:|---:|---:|
| Native crop area | 43 / 107 | 39 / 107 | 38 / 107 |
| Laplacian edge energy | 18 / 107 | 38 / 107 | 64 / 107 |
| Grayscale intensity spread | 61 / 107 | 34 / 107 | 25 / 107 |

Crop size showed no association with correct candidates. Edge energy and intensity spread showed strong and opposite associations between tracks. Within a track the effect was small: frames in a track's top edge-energy quartile matched the label 35.5% of the time against 27.7% in its bottom quartile, and 33.1% against 30.0% for area. The between-track pattern is confounded with kit and player in a single match and does not identify blur as a cause. Weighting five frames by size and edge rank changed one decision.

### Visual review

A reviewer inspected the five sampled frames of 20 deterministically drawn tracks (12 known, eight unreadable) before seeing labels or predictions. Pixels, membership and per-frame notes remain private. [Aggregate review](../../results/jersey-game8-diagnosis-001/visual-review.json)

| 100 reviewed frames | Known tracks (60 frames) | Unreadable tracks (40 frames) |
|---|---:|---:|
| Digits clearly transcribed | 15 | 0 |
| Partial marks | 4 | 1 |
| No discernible digits | 30 | 30 |
| Uncertain | 11 | 9 |

All 15 transcriptions matched the track label. Nine of the 12 known tracks had at least one transcribable frame among the five, and the frozen five-frame candidate was correct on five of those nine. Three known tracks showed no transcribable digit in any sampled frame. Across all 100 frames the reviewer recorded directional smear in 15, truncation in 12 and overlap in 11.

Two observations follow, both from a small sample. Most uniformly sampled frames of a readable track do not show the number, so an unweighted mean pools mostly uninformative frames. The reader also failed on some tracks where a person could read the digits in the same frames.

### What the evidence supports

1. **Number evidence is the primary limitation.** About two thirds of the historical rule's errors on game 8 are wrong top candidates on numbers that were almost all present in fitting. Thresholds, calibration and more frames cannot recover them.
2. **The decision rule is a secondary, real loss.** The 0.35/0.60 band discarded 58 correct candidates. A no-abstention rule recovered roughly 40 decisions out of fold.
3. **Calibration is a minor factor.** Confidence is overstated by about nine points and a scalar correction fixes most of it without changing any candidate.
4. **Unreadable detection needs its own signal.** Scores built from confidence and image measurements reached at most 0.67 ROC-AUC and no rule met the numeric-coverage and unreadable-recall floors together.
5. **A decision rule alone cannot meet the earlier criteria with this classifier.** Changing the model is justified by this evidence. Retraining the same 100-way classifier on the same three matches is not shown to help.

The number-specific collapse onto a few classes is consistent with the classifier having learned match-specific appearance in its three fitting games instead of digit shape. That explanation is a hypothesis. This analysis did not test it.

### Frozen controls

The design required a diagnostic challenger when no candidate met the floors. The six-feature readability probe had the smallest summed shortfall (16.8 points of numeric coverage) and is frozen with its whole-game refit in [frozen-rule.json](../../results/jersey-game8-diagnosis-001/frozen-rule.json). The historical rule remains the control. The challenger is a comparator for future work. It is not expected to meet the criteria on new matches and has not been evaluated on any.

### Recommended next methodology

1. **Measure match shift inside the exposed release first.** Refit the historical recipe from its ImageNet initialization with each of games 4, 6 and 9 held out in turn, under a fixed per-track frame budget. The recovered backbone has seen all three matches, so a head-only refit on its features would leak. The recovered holdout shared matches with fitting and read 141 of 153 at five frames. If held-out-match accuracy falls toward the game 8 level, the failure belongs to the fitting recipe and split, and match-grouped model selection is the first correction. This needs no new data. Measure its CPU cost on a subsample before committing to the three refits.
2. **Test a learned legibility signal on the same folds.** Use the unreadable tracks that historical fitting excluded to fit an explicit readable/unreadable output, at frame and track level. Compare it with the 0.58 to 0.67 ROC-AUC of the game 8 scores above.
3. **Only then compare model changes, one at a time.** Candidates are digit-compositional outputs and legibility-filtered pooling. Both are established methods and would be reproduced as baselines, not presented as new. Select on leave-one-match-out folds and use game 8 for development checks only. [Koshkina and Elder, 2024](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Koshkina_A_General_Framework_for_Jersey_Number_Recognition_in_Sports_Video_CVPRW_2024_paper.html) · [Grad, 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.html) · [Literature matrix](../../docs/literature-matrix.md)
4. **Evaluate on new matches.** The local releases are exhausted: games 4, 6 and 9 are exposed, game 8 is now development and games 7 and 11 were scored once and stay sealed against tuning. A fresh evaluation needs newly authorized match-disjoint material, a model and rule frozen before inference, and enrollment planned around paired discordance and between-match variation.

### Limitations

- One match and 33 numbers. Tracks of the same player are correlated, and no interval is reported for these counts.
- The folds are contiguous sequence blocks within the same game. Out-of-fold estimates share kits and probably players with their fitting data.
- The visual review covers 20 tracks and one reviewer.
- Edge energy and intensity spread are static proxies. They cannot identify motion blur or occlusion.
- The exposure readback and this interpretation were written after the scores were read.
- Absolute rates here are unweighted census counts for game 8. The independent study used a weighted stratified sample of games 7 and 11, so the two sets of percentages are not directly comparable.

### Reproducing the analysis

The inputs are private to the research workstation. The scorer refuses an incomplete capture and every command writes new files only. Analysis used Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1 and scikit-learn 1.8.0. Capture used PyTorch 2.7.0 and torchvision 0.22.0 on CPU in FP32.

```sh
python scripts/analyze_jersey_game8.py /private/run /public/results
python scripts/review_jersey_game8.py summarize /private/run/roster.json /private/run/visual /private/run/track-diagnostics.json /public/results/visual-review.json
python scripts/check_jersey_game8_exposure.py /private/train-index.sqlite /public/results/diagnostics.json /public/results/exposure.json
python scripts/plot_jersey_game8.py /public/results
python -m unittest discover -s tests -p test_jersey_game8.py -v
```
