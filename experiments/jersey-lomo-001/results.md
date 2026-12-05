# Held out of fitting, whole-number jersey reading falls to 16% and tracks what the recipe has seen

**Completed on 5 December 2026. Development evidence on the exposed release, not independent validation.** The historical EfficientNet-B0 recipe was refit three times from `IMAGENET1K_V1` with one match held out each time. At epoch 15, five uniform frames ranked the labeled number first on **152 of 950** held-out known-number tracklets (16.0%), against **267 of 282** (94.7%) on same-match tracklets that share players and kits with fitting. Every fold passed the registered adequacy gate, so the gap is not under-fitting. Accuracy was 0 of 266 on the tracklets whose number never occurred with that kit in fitting. [Registered protocol](protocol.md) · [Provenance audit](provenance.md) · [Aggregate results](../../results/jersey-lomo-001/summary.json)

Games 7 and 11 were not read and game 8 was not scored. Nothing was selected or tuned on the held-out matches: every fold stopped at the registered epoch 15. The unreadable held-out tracklets were scored and their logits kept privately for a later readability study. No readability result is reported here.

### Verification

All three folds exited with code 0. Each has 15 logged epochs that match `epochs.jsonl`, 15 per-epoch weight files and a resumable state, giving 45 epochs and 45 weight files. The saved 25-frame logits cover exactly each fold's same-match and held-out tracklets and reproduce the published held-out counts. Roster, protocol and initialization hashes match the registered provenance. The weights and logits stay on the research workstation, and the summary records the SHA-256 of each epoch-15 model.

### Epoch-15 results

Top-1 on known-number players and goalkeepers by mean probability, with no threshold.

| Held-out match | Fitting tracklets | Same-match holdout, five frames | Held out, one frame | Held out, five frames | Held out, 25 frames |
|---|---:|---:|---:|---:|---:|
| 4 | 557 | 91/97 (93.8%) | 49/296 (16.6%) | **54/296 (18.2%)** | 56/296 (18.9%) |
| 6 | 528 | 87/92 (94.6%) | 18/330 (5.5%) | **22/330 (6.7%)** | 23/330 (7.0%) |
| 9 | 533 | 89/93 (95.7%) | 66/324 (20.4%) | **76/324 (23.5%)** | 81/324 (25.0%) |
| Mean over matches | | 94.7% | 14.2% | **16.1%** | 17.0% |
| Pooled | | 267/282 | 133/950 (14.0%) | **152/950 (16.0%)** | 160/950 (16.8%) |

Pooled five-frame top-3, top-5 and top-10 were 255 (26.8%), 325 (34.2%) and 439 (46.2%) of 950. Fitting tracklets were read 100% correctly and the last-epoch fitting frame accuracy was 97.7% to 97.9%.

**Registered adequacy gate** (same-match holdout at least 80%): passed in all three folds (93.8%, 94.6%, 95.7%). Settings were not altered.

**Held-out accuracy did not follow the holdout.** Same-match accuracy was at 94% to 96% from epoch 1. Held-out five-frame accuracy moved between 2% and 27% with no consistent trend (game 4: 16.6% at epoch 1, 21.6% at epoch 10, 18.2% at epoch 15; game 9: 20.7%, 26.5%, 23.5%). Selecting an epoch on the holdout would have chosen a point that says nothing about an unseen match.

### Numbers present and absent from fitting

| Held-out known tracklets, five frames, pooled | Correct / tracklets |
|---|---:|
| Number absent from the fold's fitting data | 0 / 181 (0%) |
| Number present in fitting | 152 / 769 (19.8%) |
| of which: kit and number seen together in fitting | 117 / 223 (52.5%) |
| of which: kit seen, but the number only with another kit | 0 / 85 (0%) |
| of which: kit absent from fitting | 35 / 475 (7.4%) |

A whole-number classifier cannot be right on the 181 tracklets whose class is absent from fitting (19% of the 950). Of the 769 tracklets whose number was fitted, the classifier read 117 of the 223 whose number it had seen with the same kit, and none of the 85 whose number it had seen only in another kit. Where the kit was absent it read 35 of 475.

| Held-out squad | Kit in fitting | Five-frame top-1 |
|---|---|---:|
| 4a | No | 7/149 (4.7%) |
| 4b | Yes, game 9 | 47/147 (32.0%) |
| 6a | No | 10/164 (6.1%) |
| 6b | No | 12/166 (7.2%) |
| 9a | No | 6/163 (3.7%) |
| 9b | Yes, game 4 | 70/161 (43.5%) |

![Epoch curves, held-out accuracy by frame budget and accuracy by exposure](../../results/jersey-lomo-001/comparison.png)

### Registered predictions

| Prediction fixed before fitting | Observed | Outcome |
|---|---:|---|
| Kit absent, number in fitting: top-1 below 20%. At or above 50% would contradict | 35/475 (7.4%) | Held |
| Kit and number seen together: top-1 above 70% | 117/223 (52.5%) | Not met |

The protocol labels this combination mixed. The first prediction held with a wide margin, and the second failed in the other direction from the one that would contradict the account. The recipe reads numbers well only in a kit it has seen them in. Even there it reached 52.5%, not 70%. Two of the six squads fall in that group, so these are two squads' worth of evidence.

### What this does and does not show

- **Fitting a whole-number classifier on three matches does not transfer to a fourth.** The result holds across all three folds and the four squads whose kit never appeared in fitting scored 3.7% to 7.2%.
- **The mechanism is consistent with a kit-and-number shortcut but is not isolated.** Whole-number labels, a kit-colour cue and repeated players in one kit are confounded here. No experiment varied them independently.
- **Not an independent test.** The three matches are in the release the recovered classifier was fitted on. Games 7 and 11 and game 8 were not used. The same-match 94.7% repeats the historical design and says nothing about unseen matches.
- **The recovered classifier's game 8 figure (37.4%) is not comparable.** It was fitted on all three matches, which includes a kit game 8 shares.
- **Descriptive counts only.** Tracklets of one player are correlated and there are six held-out squads, so no interval or test is reported. Only squads 4b and 9b share a kit with another exposed match.

### Deviations that remain

No balls in fitting, a fixed 200-frame pool per tracklet instead of a fresh draw, a 106,496-presentation epoch and no model selection, all registered in the [protocol](protocol.md). They could change absolute numbers. They do not explain a 0% on classes absent from fitting.

### Cost

Each fold fitted for 21 to 22 minutes (1,349, 1,279 and 1,256 s) at a mean 1,194 to 1,283 images/s, 65 minutes in total, on one RTX 5070 Ti Laptop GPU with PyTorch 2.7.0 and CUDA 12.8. Peak GPU memory was 7.2 GB allocated and 8.0 GB reserved at batch 256. The model has 4,135,648 parameters.

### Next model improvement

The evidence points to the output representation first. A whole-number head makes 181 of 950 held-out tracklets unreachable by construction, and recognized none of the 85 whose number was only seen under a different kit. Those two groups are 266 tracklets (28%) at exactly 0%. A digit-compositional head, with number length and tens and units digit outputs, shares evidence across numbers and across kits, since each digit occurs in many numbers. It can read a number absent from fitting and removes the closed set.

The next study should change only that head. It should keep the folds, recipe, budget, frame sampling and ImageNet initialization fixed, and score the strata above. Its registered outcomes are movement off zero on the 266 tracklets and on the 475 kit-absent tracklets with fitted numbers, with the whole-number head's 7.4% as the comparator. If digit heads still read kit-present tracklets far better than kit-absent ones, the shortcut sits in the image features and the next single change is a kit-invariant input, such as colour augmentation or a torso crop. Digit-level and legibility-filtered recognition are established methods ([Koshkina and Elder, 2024](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Koshkina_A_General_Framework_for_Jersey_Number_Recognition_in_Sports_Video_CVPRW_2024_paper.html), [Grad, 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.html)). The contribution here would be the exposure-stratified, match-held-out comparison under one fixed budget. The readability study can reuse the saved held-out logits and stays a separate comparison.

### Reproducing the summary

```sh
python scripts/summarize_jersey_lomo.py /private/train-index.sqlite /private/tracking/train /private/metadata-hashes.json /private/run /public/results
python scripts/plot_jersey_lomo.py /public/results/summary.json /public/results/comparison.png
```
