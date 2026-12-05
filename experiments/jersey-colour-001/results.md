# Stronger colour augmentation improved unseen-kit reading by 3.16 points and missed the five-point target

**Completed 5 December 2026.** On 475 held-out tracklets whose kit was absent from fitting but whose number was present, the digit head read 51 numbers correctly with its original augmentation and 66 with stronger augmentation. The registered target was 75. On all 950 known-number tracklets the change added six correct readings. These are development results from three matches in the previously exposed training release. [Registered protocol](protocol.md) · [Paired results](../../results/jersey-colour-001/comparison.json)

## Paired five-frame results

Each row uses the same player or goalkeeper tracklets, epoch 15, five rank-uniform observations and mean class probability. A gain is a tracklet that only the augmented digit head read correctly, a loss one that only the original digit head read correctly.

| Held-out game | Known tracks | Whole-number | Digit head | Colour-augmented digit head | Gains | Losses |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 296 | 54 | 64 | 68 | 20 | 16 |
| 6 | 330 | 22 | 31 | 33 | 23 | 21 |
| 9 | 324 | 76 | 77 | 77 | 18 | 18 |
| Pooled | 950 | 152 (16.0%) | 172 (18.1%) | 178 (18.7%) | 61 | 55 |

The two digit heads both succeeded on 117 tracks and both missed 717. The equal count on game 9 hides 36 decisions that exchanged a correct and an incorrect answer. Directly paired against the whole-number model, the augmented model gained 69 and lost 43. The original digit model gained 53 and lost 33 against that same baseline. Equal weighting of matches gives 16.1%, 18.3% and 18.9% respectively. [Three-model readback](../../results/jersey-colour-001/verification.json)

![Five-frame top-1 accuracy for all three models, by held-out development match and by kit and number exposure](../../results/jersey-colour-001/comparison.png)

## Registered decisions

| Endpoint | Required | Observed with augmented digit head | Outcome |
|---|---|---|---|
| Kit absent, number fitted | Gain ≥5 points over 51/475 and more gains than losses in ≥2 games | 66/475 (13.9%), up 3.16 points from 10.7%. Gains/losses by game were 17/5, 23/21 and 9/8. | Missed pooled margin by 9 correct readings. Direction criterion passed in 3/3 games. |
| Overall accuracy guard | At least 153/950, within 2 points of original digit head | 178/950, up 0.63 points | Passed |
| Number absent from fitting | At least 19/181 correct | 0/181 for all three models | Missed |

The protocol required both the unseen-kit effect and the overall guard to support the augmentation. Only the guard passed. On unseen kits the augmentation gained 49 readings and lost 34. When the kit and number had appeared together, it gained 12 and lost 21, moving from 121/223 (54.3%) to 112/223 (50.2%). Where the kit was present but the number had never appeared with it, all three models read 0/85. That last group includes 14 tracks whose number was absent entirely, so the four exposure groups in the figure overlap. [Exposure definitions and paired counts](../../results/jersey-colour-001/comparison.json)

## Other registered outcomes

| Correct tracklets | Whole-number | Digit head | Colour-augmented digit head |
|---|---:|---:|---:|
| One frame, top-1 / 950 | 133 | 136 | 127 |
| 25 frames, top-1 / 950 | 160 | 187 | 191 |
| Five frames, top-3 / 950 | 255 | 307 | 298 |
| Five frames, top-5 / 950 | 325 | 394 | 372 |
| Five frames, top-10 / 950 | 439 | 501 | 484 |
| Five frames, same-match inner holdouts / 282 fold observations | 267 | 269 | 269 |

On the 181 unseen-number tracks, the augmented head placed the answer in its top 3, 5 and 10 on 2, 7 and 23 tracks respectively. The original digit head did so on 6, 11 and 26. All three augmented folds cleared the registered 80% same-match adequacy gate (93/97, 87/92 and 89/93). That is 95.4% across the inner holdouts, against 18.7% on the held-out matches. The fixed endpoint avoids selecting a more favourable epoch from the curves. [Epoch curves](../../results/jersey-colour-001/epoch-curves.png) · [Fold summaries](../../results/jersey-colour-001/summary.json)

| Squad | Known tracks | Whole-number | Digit head | Colour-augmented digit head |
|---|---:|---:|---:|---:|
| 4a | 149 | 7 | 7 | 19 |
| 4b | 147 | 47 | 57 | 49 |
| 6a | 164 | 10 | 21 | 9 |
| 6b | 166 | 12 | 10 | 24 |
| 9a | 163 | 6 | 13 | 14 |
| 9b | 161 | 70 | 64 | 63 |

## Checkpoints and compute

All three augmented folds exited successfully. Verification loaded each of the 45 epoch weight files against the registered architecture, checked finite weights and training-batch counter increments from the pinned initialization, and matched each final state to its epoch-15 weights and log. The saved scoring arrays covered each expected inner and held-out ID once per fold. Readback from all three models reproduced each fold's top-1/3/5/10 counts at all three frame budgets. The published verification file contains hashes, aggregate costs and paired counts. Weights, images and individual predictions remain in private storage. [Verification record](../../results/jersey-colour-001/verification.json) · [Verification script](../../scripts/verify_jersey_colour.py)

| Recorded measure | Whole-number | Digit head | Colour-augmented digit head |
|---|---:|---:|---:|
| Total parameters | 4,135,648 | 4,033,168 | 4,033,168 |
| Output-head parameters | 128,100 | 25,620 | 25,620 |
| Fitting seconds, games 4 / 6 / 9 held out | 1,349 / 1,279 / 1,256 | 1,751 / 1,679 / 1,893 | 1,329 / 1,320 / 1,294 |
| Total fitting minutes | 64.7 | 88.7 | 65.7 |
| Fitting presentations per second, all folds | 1,234 | 900 | 1,216 |
| Peak GPU reservation across folds, MiB | 7,992 | 7,990 | 7,990 |
| Total final scoring seconds, all partitions | 31.9 | 36.4 | 31.5 |

Each condition used 4,792,320 fitting presentations across three folds. Fitting time sums the epoch training intervals on the RTX 5070 Ti Laptop GPU. Actual durations varied across runs on the shared workstation. The timings cannot isolate an augmentation-related speed effect. Final scoring times cover the batched fitting, inner and held-out scoring passes. Per-track deployment latency was unmeasured.

## Scientific assessment and remaining work

The defensible manuscript contribution is an **empirical account of cross-match generalization failure**. Under the same split, frame budget and epoch, both digit heads exceed 95% on same-match holdouts and stay below 19% on held-out matches. The augmentation improved readings on some unfamiliar kits while losing readings on familiar kit–number pairs. Stronger hue jitter and more frequent grayscale were changed together. Player identity, kit design, luminance and match conditions co-vary. This study cannot identify which cue caused an error or establish a new colour-invariant recognition method.

Three matches, six squads, correlated tracklets and one seed per condition limit inference. Kit labels came from the prior visual and annotation audit. Known-number scoring does not measure unreadability, abstention or coverage in deployment. Tracklets sharing a player are correlated, and the protocol specified descriptive paired counts without hypothesis tests or confidence intervals. Games 7 and 11 were outside this comparison.

For independent validation, obtain authorized, previously unused matches with source-match identifiers, readable and unreadable labels, and adequate representation of unseen kits and numbers. Before scoring, fix the models or final fitting recipe, decision and abstention rules, primary margin, cohort size, paired analysis and match-level uncertainty. Check overlap against every previously exposed match and lock the roster. For the manuscript, present this comparison as development evidence alongside the earlier independent study under its own endpoint, document the negative registered outcomes, and quantify seed variability before attributing small gains to the method. Independent validation remains pending.

## Reproducing the aggregates

Use the project's existing environment and authorized training metadata. The three supplied fold JSONs are the trainer's original summaries. The analysis commands below accept paths to the training index, source tracking train directory and metadata hash manifest (the three positional `$source` entries). Use a fresh output directory containing copies of the three fold summaries for regeneration. The verifier reads the published study summaries from the checkout. All scripts create new output files.

```powershell
$source = @('runs/jersey-investigation-data/train-index.sqlite', 'data/tracking-3777f456/train', 'runs/jersey-independent-cohort-001/metadata-hashes.json')
$protocol = 'experiments/jersey-colour-001/protocol.json'
# Set $out to the fresh directory containing the fold summaries.
python scripts/summarize_jersey_lomo.py @source runs/jersey-colour-001/run $out --protocol $protocol
python scripts/compare_jersey_heads.py @source $protocol runs/jersey-digit-001/run runs/jersey-colour-001/run "$out/comparison.json" --labels 'digits,colour'
python scripts/verify_jersey_colour.py @source runs runs/jersey-lomo-001/init/efficientnet_b0_rwightman-7f5810bc.pth "$out/verification.json"
python scripts/plot_jersey_heads.py "$out/comparison.json" "$out/comparison.png" --previous results/jersey-digit-001/comparison.json --labels 'digits,colour' --display 'Digit head,Colour-augmented digit head' --title 'Jersey number recognition across three held-out development matches'
python scripts/plot_jersey_lomo.py "$out/summary.json" "$out/epoch-curves.png" --title 'Colour-augmented digit head across the three development folds'
```
