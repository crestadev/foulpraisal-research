# Does colour-robust fitting help a digit-head jersey reader on a kit it has not seen?

**Registered 5 December 2026 before any colour-robust fold was fitted.** The digit-head refits raised held-out five-frame top-1 from 152 to 172 of 950 tracklets but stayed at 51 of 475 (10.7%) where the kit was absent from fitting, against 121 of 223 (54.3%) where kit and number were seen together. This study changes one thing, the colour augmentation used in fitting, and refits the same three folds. [Comparator protocol](../jersey-digit-001/protocol.md) · [Comparator results](../jersey-digit-001/results.md) · [Frozen settings](protocol.json)

The folds lie inside the release that the recovered classifier was fitted on. Results are development evidence, not independent validation. Games 7 and 11 are not read and game 8 is not scored.

### The single change

| Fitting transform | Comparator (digit head) | This study |
|---|---|---|
| Hue jitter | ±0.05 | ±0.5, the full hue range |
| Random grayscale | probability 0.1 | probability 0.5 |

Everything else is identical and enforced by the trainer and the comparison script: the digit head, `IMAGENET1K_V1` initialization, seed (so folds, sampling draws and frame pools), geometry, brightness, contrast and saturation jitter, blur, erasing, AdamW at 0.001, batch 256, bfloat16 and 15 epochs without selection. The scoring transform is unchanged, so held-out crops keep their real colours. The 0.5 settings are fixed before fitting and are not tuned. Grayscale removes hue but not luminance, and kits differ in luminance too, so the change can reduce the colour cue without removing the kit's appearance.

### Registered outcomes and criteria

Computed at epoch 15 on the 950 held-out known-number tracklets, five uniform frames, mean probability, paired by tracklet with the digit-head comparator.

1. **Unseen-kit effect.** Top-1 on the 475 tracklets whose kit is absent from fitting and whose number was fitted must rise by at least 5 percentage points over the comparator's 51 of 475 (to at least 75), with more gains than losses in at least two of the three matches.
2. **Overall guard.** Pooled held-out top-1 must not fall more than 2 percentage points below the comparator's 172 of 950 (at least 153).
3. **Unseen numbers.** At least 10% (19 of 181) top-1 on numbers absent from fitting. The comparator scored 0.

Colour-robust fitting is judged supported only if criteria 1 and 2 are both met. Criterion 3 is reported separately. Also reported: the exposure strata, top-3, top-5, top-10, one and 25 frames, per squad and match, discordant pairs, the same-match holdout, per-epoch curves, parameters and fitting cost. A fold below the 80% same-match gate is reported as under-fitted. Nothing is tuned, and a different setting is a new study.

### Reporting limits

Tracklets of one player are correlated, there are six held-out squads and one seed per condition, so seed variation cannot be separated from the augmentation's effect and no intervals or tests are reported. Passing criterion 1 would not by itself show colour invariance, because no experiment here recolours held-out crops. The study makes no novelty claim. Colour augmentation and grayscale are standard methods. Weights and logits stay on the research workstation.
