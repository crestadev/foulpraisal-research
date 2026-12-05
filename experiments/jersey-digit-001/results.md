# A digit-compositional head adds 2 points on held-out matches and leaves the kit dependence in place

**Completed on 5 December 2026. Development evidence on the exposed release, not independent validation.** Replacing the 100-way output with a tens-and-units head, and nothing else, raised pooled five-frame top-1 on the 950 held-out known-number tracklets from **152 to 172** (16.0% to 18.1%). That is +2.1 points, below the registered 5-point criterion. It read **none of the 181** tracklets whose number was absent from fitting, and only **51 of 475** (10.7%) where the kit was absent but the number was fitted. The kit dependence remains. [Registered protocol](protocol.md) · [Parent results](../jersey-lomo-001/results.md) · [Aggregates](../../results/jersey-digit-001/comparison.json)

Games 7 and 11 were not read and game 8 was not scored. Each fold stopped at the registered epoch 15 and nothing was tuned. All three folds exited 0 with 15 logged epochs and 15 per-epoch weight files each. The saved logits reproduce the published counts, and the trainer enforced that the protocol differs from its parent only in the head. Weights and logits remain private.

### Accuracy and paired decisions

Known-number top-1, five uniform frames, mean probability, epoch 15. Pairing is by tracklet with the whole-number refits on identical folds, sampling draws and frames.

| Held-out match | Whole-number | Digit head | Digit only correct | Whole-number only correct |
|---|---:|---:|---:|---:|
| 4 | 54/296 (18.2%) | 64/296 (21.6%) | 20 | 10 |
| 6 | 22/330 (6.7%) | 31/330 (9.4%) | 18 | 9 |
| 9 | 76/324 (23.5%) | 77/324 (23.8%) | 15 | 14 |
| Mean over matches | 16.1% | 18.3% | | |
| Pooled | 152/950 (16.0%) | **172/950 (18.1%)** | **53** | **33** |

Pooled, 119 tracklets were read by both heads and 745 by neither. Other pooled counts, digit head against whole-number: one frame 136 against 133, 25 frames 187 against 160, top-3 307 against 255, top-5 394 against 325, top-10 501 against 439. The same-match holdout was 269 of 282 (95.4%) against 267, and all folds passed the 80% adequacy gate (95.9%, 93.5%, 96.8%).

### Numbers and kits seen in fitting

| Held-out stratum, five frames, pooled | Whole-number | Digit head | Digit only / whole-number only |
|---|---:|---:|---:|
| Number absent from fitting (181) | 0 | 0 | 0 / 0 |
| Kit seen, number only under another kit (85) | 0 | 0 | 0 / 0 |
| Kit absent, number fitted (475) | 35 (7.4%) | 51 (10.7%) | 32 / 16 |
| Kit and number seen together (223) | 117 (52.5%) | 121 (54.3%) | 21 / 17 |

On the 181 absent numbers the digit head placed the correct number in its top-3, top-5 and top-10 on 6, 11 and 26 tracklets (the whole-number head cannot). It never ranked it first. By squad, the digit head scored 4a 7 and 4b 57, 6a 21 and 6b 10, 9a 13 and 9b 64, against 7, 47, 10, 12, 6 and 70.

![Held-out top-1 by match and by exposure for both heads](../../results/jersey-digit-001/comparison.png)

### Registered outcomes

| Criterion fixed before fitting | Observed | Outcome |
|---|---|---|
| Primary: pooled top-1 at least 5 points higher, and more gains than losses in at least two matches | +2.1 points (+20 tracklets). Gains exceeded losses in 3 of 3 matches | **Not met** |
| Mechanism: at least 10% (19 of 181) on numbers absent from fitting | 0 of 181 | **Not met** |
| Shortcut: kit-absent, number-fitted accuracy below 20% means the kit dependence remains | 51 of 475 (10.7%) | **Shortcut remains** |

### Parameters and cost

| | Whole-number | Digit head |
|---|---:|---:|
| Parameters, total / head | 4,135,648 / 128,100 | 4,033,168 / 25,620 |
| Fitting time per fold | 1,349, 1,279, 1,256 s | 1,751, 1,679, 1,893 s |
| Fitting time, three folds | 3,884 s (64.7 min) | 5,323 s (88.7 min) |
| Mean fitting throughput | 1,194 to 1,283 images/s | 861 to 955 images/s |
| Peak GPU memory reserved | 8.0 GB | 7.9 to 8.0 GB |

The head removes 102,480 parameters (2.5%). Fitting was 37% slower. The cause was not isolated, since the runs shared a machine and the loss and decoding code differ, so the figure is not a property of the method. CPU inference latency was not measured.

### Conclusions and limits

- **A modest gain, not a solution.** Gains exceeded losses in every match and in the kit-absent stratum (32 against 16), but the pooled difference is 20 tracklets of 950, below the registered criterion.
- **The closed set was not the main barrier.** The digit head can score unseen numbers but ranked none first. Joint scoring still favours combinations it fitted, so the 181 tracklets stay unreachable at top-1.
- **The kit dependence persists.** Accuracy remains about five times higher where the kit and number were seen together (54.3%) than where the kit was absent (10.7%), and 0 of 85 where the number was seen only under another kit.
- **Limits.** Six held-out squads, correlated tracklets, no intervals or tests, and counts under a single seed, a single fitting budget and an unchanged learning rate. The summed loss doubles the gradient scale at the same learning rate. The study cannot separate the head's effect from seed variation. It is not independent validation and makes no novelty claim.

### Recommended next improvement

Remove the colour cue that identifies the kit, using the digit head as the new comparator. The registered contingency pointed here, and the shortcut stratum confirms it: the 54.3% to 10.7% gap persists under a different output representation, so the dependence is in the image features and not the label space. Randomizing colour over the full hue range with frequent grayscale during fitting, leaving architecture, folds, budget and sampling unchanged, tests that directly. Success is movement of the kit-absent stratum, fixed before fitting at a stated margin over 10.7%. A torso crop would not remove the shirt colour, which is why it is not the first choice. That is one change and a hypothesis. Seed variation should be measured before any further claim.
