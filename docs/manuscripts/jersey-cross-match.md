# Beyond Within-Match Accuracy: An Empirical Investigation of Cross-Match Generalization in Football Jersey Number Recognition

**Preliminary research draft · Foulpraisal Research · 5 December 2026**

The experimental record closes at `989fbfa`. The three-model comparison is development evidence. The earlier independent baseline study tested a different, frozen reader. [Evidence checkpoint](https://github.com/crestadev/foulpraisal-research/commit/989fbfa2eb5c5627166f67abb87c3faecc7e1490)

## Abstract

How much does reading a football jersey on a familiar match tell us about reading one in another match? We compared three EfficientNet-B0 fitting recipes on the same 950 known-number tracklets, holding out each of three development matches in turn. Five-frame top-1 accuracy was 94.7–95.4% on same-match holdouts and 16.0–18.7% on held-out matches. A digit-compositional head gained 53 correct readings and lost 33 against a whole-number head. Stronger colour augmentation gained 61 and lost 55 against the digit head. On unfamiliar kits with fitted numbers it improved from 51/475 to 66/475, below the registered target of 75. All three readers scored 0/181 on numbers absent from fitting. In a separate independent study of the historical reader, five frames reduced median crop-to-decision time from 3,354 to 48.7 ms. The accuracy-difference lower bound and decision coverage missed their targets. These observations quantify a large cross-match generalization gap and a practical speed benefit under different evaluation conditions. The mechanism behind the gap and the performance of the three refits on fresh matches remain open.

## Introduction

An ordered tracklet can contain hundreds of views of the same player, only a few of which show the back of the shirt. The player, kit and broadcast conditions recur across tracklets from one fixture. A reader can score well on a same-match split while its ability to read numbers in another fixture remains unknown.

We studied that question at the input boundary of a jersey reader. Every method receives the same supplied player crops. This lets us identify the tracklets on which an apparent improvement actually corrects or introduces an error. A separate service-time comparison addresses how much computation can be saved by reading fewer crops.

## Research problem and questions

1. How does exact whole-number accuracy change between a same-match tracklet holdout and a withheld match, with the fitting budget and frame policy fixed?
2. Does replacing the whole-number head with tens and units, or strengthening fitting-time colour augmentation, improve paired recognition on unfamiliar kits or numbers absent from fitting?
3. How much of the historical reader's error is already present in its number ranking, and how much is introduced when it must issue a number, declare the jersey unreadable or abstain?
4. On independently identified matches, does a five-frame budget reduce service time while meeting registered accuracy and coverage requirements?

## Related work

SoccerNet-Tracking provides trajectories and spatial annotations in broadcast football. Its source metadata makes it possible to trace a released crop tracklet to a fixture. At a broader scale, WILDS formalizes evaluation under naturally occurring distribution shifts. Here, the fixture is the grouping variable, and kit and number exposure describe what a particular refit encountered. [Cioppa et al., 2022](https://doi.org/10.1109/CVPRW56347.2022.00393) · [Koh et al., 2021](https://proceedings.mlr.press/v139/koh21a.html)

Koshkina and Elder filter distractors and illegible frames, localize the torso and aggregate recognition over time. Grad combines digit predictions with uncertainty-based filtering and a tracklet invisibility decision. These studies establish precedents for digit-level outputs, temporal aggregation and explicit legibility handling. Our comparison asks how existing, comparatively simple choices behave on identical tracks under a known change of match. The published systems used different models, supervision and evaluation sets, so their reported accuracies do not provide paired comparisons here. [Koshkina & Elder, 2024](https://doi.org/10.1109/CVPRW63382.2024.00329) · [Grad, 2025](https://doi.org/10.1109/CVPRW67362.2025.00607)

EfficientNet supplies the common backbone. Temperature scaling provides a way to examine confidence while holding the winning label fixed. This distinction is important when the costliest error is ranking the wrong number first. [Tan & Le, 2019](https://proceedings.mlr.press/v97/tan19a.html) · [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)

## Dataset and experimental methodology

The SoccerNet jersey task labels a tracklet with a number from 1 to 99 or `-1` when a number is invisible throughout. We restrict eligibility to players and goalkeepers. The published provenance record links all 1,427 training and 1,211 public test folders to their annotated source trajectories using ordered frame IDs and crop dimensions. Crop digests and source intervals support duplicate and overlap checks. Global player identity across matches remains uncertain. [Official task specification](https://www.soccer-net.org/tasks/jersey-number-recognition) · [Source linkage and cohort](../../experiments/jersey-independent-001/provenance.md)

| Evidence | Data and unit | Endpoint and interpretation |
|---|---|---|
| Historical baseline, independent | Games 7 and 11, each contributing 40 known and 24 unreadable tracks. All arms scored the same 128 tracks from 642 eligible. | Whole-cohort exact decisions, including unreadable labels. Estimates weight each match equally and restore the known/unreadable prevalence within each match. |
| Failure diagnosis, development | Census of game 8. The 396 tracks comprise 321 known and 75 unreadable across 19 clips and 164,363 crops. | Raw number ranking, confidence and decision failures. Calibrators and readability probes were fitted using five contiguous, nonoverlapping clip folds within the game. |
| Model comparison, development | Games 4, 6 and 9. Each fold fitted on two matches. Held-out matches contributed 296, 330 and 324 known-number tracks and 274 unreadable tracks in total. | Five-frame unthresholded top-1 on 950 known tracks. Unreadable tracks do not enter this endpoint. The three games belonged to the release used in historical development. |

Within the fitting matches, 15% of known tracks per match were reserved by deterministic hash rank. A match contributes the same inner holdout tracks to both folds that fit on it. Thus 282 inner observations represent 141 distinct tracks, scored twice. The inner holdout measures familiarity with the match and was never used for epoch selection. Exact crop bytes, source tracks and clip overlap were checked at fold construction. Each refit started from the pinned ImageNet weights. [Development fold protocol](../../experiments/jersey-lomo-001/protocol.md) · [Independent baseline protocol](../../experiments/jersey-independent-001/protocol.md)

## Model configurations

Each model reads RGB crops resized to 256 × 128 pixels (height × width). Five-frame inference takes rank-uniform observations across the track, uses all frames if fewer than five are available, and averages per-frame class probabilities. Secondary budgets use the midpoint or up to 25 rank-uniform frames. The known-number endpoint uses the rank of the true label. The historical operational rule instead emits `-1` below pooled maximum probability 0.35, emits a valid numeric winner at or above 0.60, and otherwise abstains. [Head and decoder](../../scripts/train_jersey_lomo.py) · [Historical decision rule](../../experiments/jersey-independent-001/protocol.json)

![Ordered crops pass through a frame sampler, an EfficientNet-B0 backbone and either a whole-number or digit head before temporal averaging.](../figures/jersey-reader.svg)

*Figure 1. The five-frame inference path. Both digit variants use the same decoder. Their colour transforms differ only during fitting.*

| Fitting recipe | Output and loss | Hue jitter / grayscale probability |
|---|---|---|
| Whole-number | Linear layer with 100 scores. One smoothed cross-entropy loss. | ±0.05 / 0.10 |
| Digit head | Two ten-way outputs for tens and units. Sum of two smoothed cross-entropies. Per-frame number scores combine both digit probabilities. Tens zero denotes a single-digit number. | ±0.05 / 0.10 |
| Colour-augmented digit head | Same output, loss and decoder as the digit head. | ±0.50 / 0.50 |

All refits used dropout 0.4, AdamW at 0.001, weight decay 0.0001, label smoothing 0.1, batch 256 and CUDA bfloat16 autocast. Each epoch sampled 106,496 presentations with inverse whole-number frequency from pools of up to 200 frames per fitting track. All runs stopped at epoch 15 on a 50-epoch cosine schedule. One matched seed was used per condition. The summed digit loss changes the gradient scale, and the augmentation intervention changes hue and grayscale together. [Digit protocol](../../experiments/jersey-digit-001/protocol.md) · [Colour protocol](../../experiments/jersey-colour-001/protocol.md)

## Comparative results

| Tracklets correct, five frames | Whole-number | Digit head | Colour-augmented digit head |
|---|---:|---:|---:|
| Same-match holdouts across folds | 267/282 (94.7%) | 269/282 (95.4%) | 269/282 (95.4%) |
| Game 4 held out | 54/296 | 64/296 | 68/296 |
| Game 6 held out | 22/330 | 31/330 | 33/330 |
| Game 9 held out | 76/324 | 77/324 | 77/324 |
| Pooled held-out known tracks | 152/950 (16.0%) | 172/950 (18.1%) | 178/950 (18.7%) |
| Mean of three held-out match accuracies | 16.1% | 18.3% | 18.9% |
| Kit absent, number present in fitting | 35/475 | 51/475 | 66/475 |
| Kit and number seen together | 117/223 | 121/223 | 112/223 |
| Number absent from fitting | 0/181 | 0/181 | 0/181 |

All folds met the 80% same-match adequacy gate. The whole-number recipe met one of its two exposure predictions. Its 7.4% accuracy on unfamiliar kits with a fitted number fell below the predicted 20% ceiling. Its 52.5% on familiar kit–number pairs missed the predicted 70% floor. The digit head gained 53 tracks and lost 33 against whole-number, a net 2.11 percentage points. It missed its five-point improvement criterion and its 10% target on unseen numbers. [Whole-number results](../../experiments/jersey-lomo-001/results.md) · [Digit results](../../experiments/jersey-digit-001/results.md)

Colour augmentation gained 61 tracks and lost 55 versus the digit head. Of the 475 unfamiliar-kit tracks it gained 49 and lost 34, reaching 66/475 (13.9%) against 51/475 (10.7%). Gains exceeded losses in all three matches in this stratum. The registered target was 75/475. The all-known accuracy guard passed (+0.63 points against a −2-point floor), and the unseen-number target failed. Game 9 had 18 gains and 18 losses overall despite identical top-line scores of 77/324. On familiar kit–number pairs, the augmented head gained 12 and lost 21. The kit-seen/number-never-seen-with-that-kit group in Figure 2 includes 14 tracks in the absent-number group, so summing the exposure bars would count some tracks twice. [Track-paired counts and stratification](../../experiments/jersey-colour-001/results.md)

![Five-frame top-1 for all three models by held-out development match and exposure to the kit and number in fitting.](../../results/jersey-colour-001/comparison.png)

*Figure 2. Held-out development accuracy. The left panel includes every known track. The right panel groups tracks by the corresponding fold's fitting exposure.*

## Computational efficiency

| Measured across the three development folds | Whole-number | Digit head | Colour-augmented digit head |
|---|---:|---:|---:|
| Total / head parameters | 4,135,648 / 128,100 | 4,033,168 / 25,620 | 4,033,168 / 25,620 |
| Aggregate GPU fitting minutes | 64.7 | 88.7 | 65.7 |
| Fitting presentations per second | 1,234 | 900 | 1,216 |
| Peak reserved GPU memory, MiB | 7,992 | 7,990 | 7,990 |

Each condition processed 4,792,320 presentations on the same model of laptop GPU (RTX 5070 Ti). The fitting times exclude final scoring. Shared workstation conditions limit attribution of time differences to the training recipe. Per-track inference latency for these refits was unmeasured. [Compute and parameter verification](../../results/jersey-colour-001/verification.json)

**Independent historical baseline.** Five uniform frames reduced first-pass JPEG reads from 62,983 to 640. Median/p95 crop-to-decision service time fell from 3,354.0/6,677.3 ms for all frames to 48.7/74.8 ms for five (midpoint 18.2/33.6 ms). A 24-track timing panel used three repetitions per policy, six CPU threads and FP32 on an Intel Core Ultra 9 275HX. Timing ran from crop selection and JPEG access through decoding, transforms, inference and the final decision. Broadcast ingest, detection, tracking and one-time setup were outside the boundary. A serial confidence stop saved 22/640 reads with identical decisions, but cut median time only 3.1% against a 20% target. [Timing record](../../experiments/jersey-independent-001/results.md)

Five and full produced weighted whole-cohort exact accuracies of 21.03% and 20.98% respectively. Five alone was correct on four tracks, full alone on three, and both on 31. The paired weighted difference was +0.04 percentage points using unrounded estimates. Its one-sided 95% finite-population lower bound was −14.71 points, below the −2-point non-inferiority margin. The registered analysis inverted hypergeometric bounds for paired gains and losses within match/label strata. Five-frame decision coverage was 70.30% (target 90%), numeric coverage on known tracks 17.93% (target 85%) and unreadable recall 49.97% (target 50%). This establishes a time saving on the measured workload. The two-match study did not establish the required accuracy or coverage. [Independent results and bounds](../../results/jersey-independent-001/summary.json)

![Weighted accuracy, coverage and unreadable recall for the historical baseline alongside measured service times.](../../results/jersey-independent-001/accuracy-and-latency.png)

*Figure 3. Independent historical baseline. Both figures score tracklets. This evaluation includes unreadable tracks, weights by match and prevalence, and uses the historical reader's operational decision.*

## Error analysis

On reserved development game 8, one frame ranked the correct number first on 103/321 known tracks, five frames on 120/321 and full tracks on 121/321. Under the historical thresholds, 62 of those 120 correct five-frame candidates were issued. Another 43 became abstentions and 15 explicit unreadable predictions. The 295 errors across 396 tracks comprised 201 wrong known-number candidates, 58 suppressed correct candidates and 36 unreadable tracks answered incorrectly or left unanswered. Of the 321 known tracks, 314 carried a number present in historical fitting. A threshold change can recover some correct candidates but cannot change a wrong candidate's rank. [Diagnostic tables](../../experiments/jersey-game8-diagnosis-001/results.md)

Blocked, within-game temperature scaling improved known-number negative log likelihood from 3.270 to 3.182 nats and ten-bin calibration error from 0.100 to 0.070. Keeping the old cutoffs after rescaling reduced exact decisions from 101/396 to 70/396. The six-feature readability probe reached ROC-AUC 0.673 and average precision 0.321 at unreadable prevalence 0.189. No candidate rule met all three coverage and unreadable-recall floors. A blinded reviewer transcribed digits in 15/60 sampled frames from known tracks and 0/40 from unreadable tracks. All transcriptions agreed with track labels, yet the classifier missed four of nine known tracks with a transcribable sampled frame. The 20-track review cannot assign a visual cause to the larger set of errors. [Calibration and readability](../../results/jersey-game8-diagnosis-001/curves.json) · [Visual review](../../results/jersey-game8-diagnosis-001/visual-review.json)

## Discussion

The observed gap between same-match and held-out accuracy was much larger than either recipe's gain on held-out matches. Five-frame sampling preserved much of the historical reader's ranking on game 8 and sharply reduced its independent service time, but neither finding repairs the weak number evidence. More compute at inference and better-calibrated confidence address different parts of the problem.

Kit exposure identifies a difficult subgroup. Two squads shared a coded kit across games, and players, numbers, luminance, camera conditions and shirt design can recur together. Those dependencies leave the mechanism unresolved. A digit representation can produce an unseen number in principle. Neither digit recipe ranked one first on the 181 observed opportunities. The defensible contribution is the paired, exposure-aware evidence about generalization and cost on this cohort.

## Limitations

- Three development fixtures, six squads and one seed per recipe give little information about between-match or training variability. Multiple tracklets may come from one player. The development counts are descriptive. The historical baseline's uncertainty bound applies to its two sampled matches.
- The inner and held-out conditions differ in player and kit exposure as well as match. The historical reader, the three refits and their metrics differ. The two independent baseline matches provide no independent accuracy estimate for the later refits.
- The kit labels are squad-level visual proxies. The same-match adequacy gate tests whether a refit learned under familiar conditions. It cannot rule out other optimization or image-quality effects. Known-only top-1 cannot establish useful unreadable handling.
- Access to source media, weights and individual predictions is restricted. The repository publishes protocols, verification code, figures and aggregates. Tracklet-level reproduction requires authorized materials. All experiments start at supplied crops, so they omit upstream detection and tracking errors.

## Conclusion

The strongest result is the size of the evaluation gap. The three recipes read roughly 95% of same-match holdout observations and at most 18.7% of pooled held-out known tracks. Neither model change cleared its registered improvement criterion. A fresh-match protocol fixes the existing weights, decision rules, paired comparisons and match-level uncertainty before enrollment. A separate, unexecuted seed plan quantifies how much the small colour contrast might vary under repeated fitting. Independent validation of the comparative models remains pending. [Frozen external protocol](../../experiments/jersey-external-001/protocol.md) · [Seed-variability plan](../../experiments/jersey-seeds-001/plan.md)

## References

1. Cioppa, A., Giancola, S., Deliège, A., Kang, L., Zhou, X., Cheng, Z., Ghanem, B., & Van Droogenbroeck, M. (2022). *SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos*. IEEE/CVF CVPR Workshops. [Publisher record](https://doi.org/10.1109/CVPRW56347.2022.00393)
2. Koh, P. W., et al. (2021). *WILDS: A Benchmark of in-the-Wild Distribution Shifts*. ICML, PMLR 139, 5637–5664. [Proceedings](https://proceedings.mlr.press/v139/koh21a.html)
3. Koshkina, M., & Elder, J. H. (2024). *A General Framework for Jersey Number Recognition in Sports Video*. IEEE/CVF CVPR Workshops. [Publisher record](https://doi.org/10.1109/CVPRW63382.2024.00329)
4. Grad, Ł. (2025). *Single-Stage Uncertainty-Aware Jersey Number Recognition in Soccer*. IEEE/CVF CVPR Workshops. [Publisher record](https://doi.org/10.1109/CVPRW67362.2025.00607)
5. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML, PMLR 97, 6105–6114. [Proceedings](https://proceedings.mlr.press/v97/tan19a.html)
6. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML, PMLR 70, 1321–1330. [Proceedings](https://proceedings.mlr.press/v70/guo17a.html)
