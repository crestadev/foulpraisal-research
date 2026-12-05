# Five frames cut jersey recognition latency but missed the accuracy and coverage criteria

**Completed on 5 December 2026.** On two held-out matches, the frozen reader scored **21.03%** whole-tracklet accuracy with five uniformly sampled frames and **20.98%** with every frame. Median crop-to-decision service time fell from **3,354 ms to 48.7 ms**. The paired accuracy difference was +0.04 percentage points, with a one-sided 95% lower bound of −14.71 points. The registered limit was −2 points. Decision coverage was 70.30% against a 90% requirement. Neither the five-frame policy nor the confidence stop met the full criteria. [Registered protocol](protocol.md) · [Machine-readable results](../../results/jersey-independent-001/summary.json)

### What was evaluated

The frozen EfficientNet-B0 historically saw games 4, 6 and 9. Game 8 was reserved for development and remains unscored. The study enrolled 40 known-number and 24 unreadable tracklets from each of games 7 and 11, giving 128 player and goalkeeper tracklets from a sampling frame of 642. Each method received the same IDs. Reported percentages give both games equal weight and restore each game's eligible prevalence of unreadable tracklets. Raw counts describe the stratified sample. A correct explicit unreadable prediction counts as a correct decision. A system abstention counts as an error in whole-cohort accuracy. [Source match linkage and cohort](provenance.md)

| Frame policy | Whole-cohort accuracy | Decision coverage | Numeric coverage on known numbers | Unreadable recall | Correct / 128 | Median / p95 service time |
|---|---:|---:|---:|---:|---:|---:|
| One midpoint | 18.14% | 78.30% | 45.28% | 25.33% | 26 | 18.2 / 33.6 ms |
| Five uniform | 21.03% | 70.30% | 17.93% | 49.97% | 35 | 48.7 / 74.8 ms |
| Full tracklet | 20.98% | 71.75% | 16.75% | 46.50% | 34 | 3,354.0 / 6,677.3 ms |
| First five in time, serial | 21.94% | 65.11% | 31.90% | 42.70% | 33 | 107.0 / 165.6 ms |
| Confidence stop within first five, serial | 21.94% | 65.11% | 31.90% | 42.70% | 33 | 103.7 / 161.8 ms |

![Accuracy, coverage and unreadable recall on two games alongside paired service-time quantiles](../../results/jersey-independent-001/accuracy-and-latency.png)

### Paired decisions and failure modes

**Five versus all.** The policies were both correct on 31 tracks. Five alone was correct on four, full alone on three, and both were wrong on 90. The small difference in raw totals masks poor absolute number recognition. Five frames issued a number on only 15 of 80 known-number tracks. Nine of those numbers were correct. It marked 42 known tracks unreadable and abstained on 23. The full-track mean-probability rule issued a number on 14 of the 80 known tracks and got ten right. Under the registered confidence rule, mean probability and plurality returned identical final decisions on every arm. Five-frame selective accuracy among issued decisions was 29.91%.

Five-frame accuracy was 22.81% in game 7 and 19.25% in game 11, compared with 24.54% and 17.43% respectively for full tracks. The sample has limited power to establish a two-point loss margin. Even a hypothetical sample with no discordant correctness outcomes yields a −11.94-point lower bound under the registered conservative, finite-population method. The inference is conditional on these two games.

**Confidence stop.** Eleven of 128 tracks ended before the fifth observation. The stop saved 22 of 640 serial frame reads. It produced exactly the same final decisions as fixed-prefix processing. The 95% accuracy-difference lower bound was −11.94 points. Median service time fell 3.1% against a registered 20% reduction requirement. The first-pass-only comparison on the same timing panel was 3.1% slower with stopping. Median observation wait from the first available frame remained 160 ms for both policies. The measured benefit is insufficient for adopting this stop rule.

**Operating point.** The five-frame gates required at least 85% numeric coverage on known tracks and 50% unreadable recall in addition to decision coverage, accuracy and cost. Observed numeric coverage was 17.93%. Unreadable recall was 49.969%, just below its floor. All 80 enrolled known-number tracks had labels represented among the 43 numbers in the fitting data. Class absence therefore cannot account for these missed reads. Attributing these errors to visibility, motion or cropping would require reviewed footage. [Supplementary label and score readback](../../results/jersey-independent-001/readback.json)

### Measured computational cost

| Frame policy | First-pass JPEG reads | First-pass forward batches | Median forward time | Median process CPU time |
|---|---:|---:|---:|---:|
| One midpoint | 128 | 128 | 16.9 ms | 31.2 ms |
| Five uniform | 640 | 128 | 42.9 ms | 109.4 ms |
| Full tracklet | 62,983 | 2,027 | 2,903.6 ms | 14,789.1 ms |
| First five, serial | 640 | 640 | 99.6 ms | 179.7 ms |
| Confidence stop, serial | 618 | 618 | 82.1 ms | 203.1 ms |

Five uniform frames consumed 98.98% fewer JPEG reads and 1.45% of full median service time. The 24-track timing panel had three repetitions per policy. Quantiles summarize each panel member's median time. Measurements used an Intel Core Ultra 9 275HX, six CPU threads and FP32. Process CPU time sums work across threads. Service time includes selection, access to supplied JPEGs, decoding, transforms, inference and the final decision. Model initialization, ZIP indexing, serialization and upstream detection/tracking have separate boundaries. The filesystem cache was available. The measurement does not model a cold broadcast-video service.

All 640 first-pass requests and 68 timing repeats were committed in the first session. The job resumed under the same recorded runtime and model and completed the remaining 172 timing requests. The original 708 request records retained the same content digest. Scoring verified all 880 registered keys and repeated decisions before opening the labels. A separate readback compared 2,026 frame observations across policies with their full-track scores. Their winning classes all agreed and the largest absolute class-probability difference was 0.00000181. The first-pass-only five/full latency ratio was 0.0106. These timing checks cover this machine and workload. [Runtime and aggregate record](../../results/jersey-independent-001/summary.json) · [Session and overlap verification](../../results/jersey-independent-001/readback.json)

### Next scientific milestone

Use the untouched development game to inspect why the current rule abstains on or labels readable numbers as unreadable. Compare the frozen reader's number evidence with tracklet legibility across confidence levels and review misreads on authorized development crops. Freeze any revised operating point before obtaining additional independent evaluation matches. Plan enrollment for the two-point margin and report per-match variation. Recovery used unthresholded plurality on known-number tracks. This study changed both match exposure and the rule for issuing numbers, unreadable decisions and abstentions. Comparing their absolute accuracies cannot isolate match shift. The present evidence supports a service-time saving for offline sampling and leaves the recognition and coverage objectives open. [Literature and scope](literature.md)

### Reproducing the measurements

Use the private blinded roster and labels built by the [provenance procedure](provenance.md) and the frozen CPU environment in the aggregate record. Supply a fresh output path for a new experiment. Pointing the measurement command at a partial compatible database resumes missing keys. The scoring and figure commands require new output filenames.

```sh
python scripts/measure_jersey_budgets.py /private/test.zip /private/jersey_efficientnet_b0.pth /private/cohort/roster.json /private/run/measurements.sqlite
python scripts/score_jersey_study.py /private/run/measurements.sqlite /private/cohort/roster.json /private/cohort/labels.json /private/run/summary.json
python scripts/check_jersey_study_readback.py /private/run/measurements.sqlite /private/run/summary.json /private/train-index.sqlite /private/cohort/labels.json /private/run/readback.json
python scripts/plot_jersey_study.py /private/run/summary.json /private/run/accuracy-and-latency.png
```
