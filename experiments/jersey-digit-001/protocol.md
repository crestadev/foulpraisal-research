# Does a digit-compositional output help a jersey reader on a match it was not fitted on?

**Registered 5 December 2026 before any digit-head fold was fitted.** The whole-number refits of the historical recipe read 16.0% of held-out known-number tracklets and none of the 266 whose number was absent from fitting or seen only under another kit. This study changes one thing, the output representation, and refits the same three leave-one-match-out folds. [Parent protocol](../jersey-lomo-001/protocol.md) · [Parent results](../jersey-lomo-001/results.md) · [Frozen settings](protocol.json)

The folds lie inside the release that the recovered classifier was fitted on. Results are development evidence and not independent validation. Games 7 and 11 are not read and game 8 is not scored.

### The single change

| | Whole-number head (parent) | Digit head (this study) |
|---|---|---|
| Output | 100-way linear layer, one class per number | 20-way linear layer: a tens head (0 means no tens digit) and a units head, 10 classes each |
| Loss | Label-smoothed cross-entropy, 0.1 | Sum of two label-smoothed cross-entropies, 0.1 each |
| Number score | Softmax probability of the class | Joint probability of tens and units. Number 0 is excluded |
| Parameters in the head | 128,100 | 25,620 |

Everything else is identical and enforced by the trainer: the same seed, and so the same folds, sampling draws and frame pools, the same `IMAGENET1K_V1` initialization and head seed, augmentation, AdamW at 0.001, batch 256, bfloat16, 15 epochs with no selection, and the same frame budgets and mean-probability aggregation. The trainer refuses a protocol that differs from the registered parent in anything except its identity fields and the head. Sampling remains inverse-frequency over whole numbers, so digits are not rebalanced. The summed loss gives the digit head twice the gradient scale of one cross-entropy at the same learning rate, which is a property of the change and is not tuned.

### Registered outcomes and criteria

All are fixed before fitting, computed at epoch 15 on the 950 held-out known-number tracklets from five uniform frames and mean probability, and paired by tracklet with the whole-number refits.

1. **Primary.** The digit head improves match-held-out reading if pooled top-1 is higher by at least 5 percentage points (48 tracklets) and the digit head gains more tracklets than it loses in at least two of the three held-out matches.
2. **Mechanism.** The digit head reads numbers absent from fitting if it scores at least 10% (19 of 181) on that stratum, where the whole-number head is 0 by construction.
3. **Shortcut.** If the digit head stays below 20% on the 475 tracklets whose kit is absent and whose number was fitted, the kit dependence is not removed by the output representation. The whole-number head scored 35 of 475 (7.4%).

Also reported: top-3, top-5, top-10, one and 25 frames, per squad, per match, the same exposure strata, discordant pairs, the same-match holdout, per-epoch curves, parameters and fitting cost. A fold below the 80% same-match adequacy gate is reported as under-fitted and its held-out result is not interpreted. Neither head is tuned. A different budget, learning rate or head design is a new study.

### Reporting limits

Tracklets of one player are correlated and there are six held-out squads, so only counts and discordant pairs are reported, without intervals or tests. The comparison is not a claim of novelty: digit-level heads are published methods ([Koshkina and Elder, 2024](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Koshkina_A_General_Framework_for_Jersey_Number_Recognition_in_Sports_Video_CVPRW_2024_paper.html), [Grad, 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.html)). Weights and logits stay on the research workstation.
