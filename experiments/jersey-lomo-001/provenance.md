# The exposed jersey matches share kits across matches, and the release labels balls as numbers

**Audited on 5 December 2026 before any leave-one-match-out model was fitted.** The official jersey training release covers three source matches with five distinct kit appearances among six squads. One kit recurs in two matches. Every ball track carries a jersey label of 1 or 2, and the historical recipe fitted and validated on them. A post hoc readback of the completed game 8 diagnosis shows that the frozen classifier was right on **114 of 126** tracklets whose kit and number it had seen together, and on **6 of 195** others. [Aggregate provenance](../../results/jersey-lomo-001/provenance.json) · [Registered protocol](protocol.md) · [Game 8 diagnosis](../jersey-game8-diagnosis-001/results.md)

This audit used labels, tracking annotations and JPEG digests of the exposed release, plus saved aggregates of the development match. It ran no classifier. Games 7 and 11 were not read.

### The historical fitting recipe

The recovered script (SHA-256 `88431e46…dc6ee`) is the only surviving record of the run. No log or environment file was recovered. [Audited source](https://github.com/crestadev/Foulpraisal/blob/add04ea2852cb462e064c3cb51e3edb79fde5ca7/ai/scripts/train_jersey_classifier.py)

| Component | Historical setting |
|---|---|
| Model | Torchvision EfficientNet-B0, `IMAGENET1K_V1` initialization, dropout 0.4, 100-way linear head. 4,135,648 parameters |
| Input | RGB resized to 256×128, ImageNet normalization |
| Data | Known-number folders of the training release. 15% of folders held out by a seeded shuffle of folder IDs |
| Frames | A fresh random draw of at most 200 frames per folder each epoch. 171,314 frames per epoch on the 871 fitting folders |
| Sampling | Inverse class-frequency frame sampling with replacement |
| Augmentation | Affine (±10°, 8% shift, 0.85–1.15 scale, 5° shear), perspective (0.15, p 0.3), colour jitter, grayscale (p 0.1), Gaussian blur on every image, random erasing (p 0.3). No horizontal flip |
| Optimization | AdamW, learning rate 0.001, weight decay 0.0001, batch 256, label smoothing 0.1, bfloat16 autocast on a CUDA GPU |
| Schedule | Cosine decay over 50 epochs, stepped per epoch, with early stopping after 12 epochs without improvement |
| Selection | Best frame accuracy on the 15% holdout. The recovered checkpoint is epoch 15 at 84.66% |

Three properties limit what that run can show. Selection and reporting used the same holdout. The holdout was drawn by folder, so all three matches sit on both sides of it (47, 50 and 56 validation folders from games 4, 6 and 9). The run seeded its generators once but enabled cuDNN autotuning and mixed-precision GPU kernels, so it is not expected to be bitwise reproducible.

### Linkage and labels

All 1,427 training folders link one-to-one to annotated source tracks in 57 sequences, using the verified linkage of the earlier study. The three matches contribute 18, 19 and 20 clips of 30 seconds. No two clips of a match overlap in time. No JPEG digest is shared between matches.

| Match | Clips | Folders | Crops | Known players and goalkeepers | Unreadable players and goalkeepers | Distinct numbers |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 18 | 449 | 254,042 | 296 | 87 | 28 |
| 6 | 19 | 482 | 236,442 | 330 | 88 | 25 |
| 9 | 20 | 496 | 242,517 | 324 | 99 | 28 |
| All | 57 | 1,427 | 733,001 | 950 | 274 | 44 |

**The jersey label copies the tracking annotation.** All 950 known player and goalkeeper folders carry exactly the number in their tracking annotation. All 274 unreadable ones have a letter there in place of a number. The label therefore states that annotators could identify the player's number for the clip. It does not state that digits are visible in a given frame, or in most frames. No unreadable folder has a known number that could serve as hidden ground truth.

**Balls are labeled as jersey numbers.** The tracking annotation names balls `ball;1` and `ball;2`, and the jersey release converts these to numbers. Seventy ball folders are labeled 1 (57) or 2 (13), and four folders with role "other" are labeled 1, 2 or 3. The historical recipe did not filter by role:

| Historical split | Players and goalkeepers | Ball | Other | Total |
|---|---:|---:|---:|---:|
| Fitting | 808 | 60 | 3 | 871 |
| Validation | 142 | 10 | 1 | 153 |

The recovered 142 of 153 validation result therefore includes 11 folders that show no jersey. Only one player folder in the whole release is labeled 2. The earlier audit recorded seven validation errors that assigned 1 to a folder labeled 2, so at least six of those seven were not players. The historical player-only accuracy was not recomputed here. This study fits and scores players and goalkeepers only.

### Squads, kits and physical players

The annotation gives each player a pitch side for the clip. The side changes between clips, so it does not name a team. Squads were recovered per match by agreement of number sets across clips. Sides were swapped in 9, 6 and 9 clips of games 4, 6 and 9. Every eligible track received a squad. Eleven of 950 known tracklets carry a number that otherwise belongs almost entirely to the opposing squad, which bounds the annotation or assignment noise near 1%.

Within a match, a squad and number identify one player as far as the metadata allows. Each such pair appears at most once per clip. There are 34, 33 and 36 pairs in the three matches, and a pair recurs in a median of 10.5, 14 and 10 clips. A folder-level holdout therefore puts the same player, in the same kit and match, on both sides of the split. That is the condition under which the historical 84.66% and 142 of 153 were measured.

Across matches the metadata has no team names. Two kinds of evidence were combined: overlap of squad number sets, and one unblinded review of 12 sampled outfield crops per squad.

| Squad | Kit in sampled crops | Known tracklets | Closest squad in another match |
|---|---|---:|---|
| 4a | Green | 149 | 8a: 10 shared numbers, including 44, 50 and 93. Different shirt colour |
| 4b | White with blue | 147 | 9b: 11 shared numbers. Same kit |
| 6a | Dark with yellow | 164 | None with the same kit |
| 6b | Red | 166 | None with the same kit |
| 9a | Red and black stripes | 163 | 8b: 12 shared numbers, including 26, 55 and 56. Same kit |
| 9b | White with blue | 161 | 4b: 11 shared numbers. Same kit |
| 8a (development) | White with green numbers | 160 | 4a, as above |
| 8b (development) | Red and black stripes | 161 | 9a, as above |

Number overlap alone does not separate these cases. Unrelated squads share up to 10 numbers (Jaccard 0.39), against 0.40 to 0.48 for the three pairs above, because low numbers are common everywhere. The kit observation carries the argument. It comes from one reviewer who knew the squad labels. Club identity and individual players across matches are not certified.

The consequence for this study is that **match-disjoint is not kit-disjoint**. Games 4 and 9 share the white and blue kit. Development game 8 shares the striped kit with game 9, and probably a squad with game 4 in a different kit.

### What the frozen classifier did on game 8, by squad

This is a supplementary readback of saved five-frame winners from the completed diagnosis. It was not planned in that study's design and involved no new inference.

| Game 8 known tracklets | Tracklets | Five-frame top-1 |
|---|---:|---:|
| Striped squad, number seen with that kit in game 9 | 126 | 114 (90.5%) |
| Striped squad, number not seen with that kit | 35 | 0 |
| White squad (kit absent from fitting), number seen under other kits | 155 | 6 (3.9%) |
| White squad, number absent from fitting | 5 | 0 |
| All | 321 | 120 (37.4%) |

The 37.4% reported for game 8 is an average of two very different regimes. Numbers 7 and 16 were worn by the striped squad in game 8 only. Both numbers occur in the fitting data under other kits, and the classifier read neither (0 of 28). The white squad shares ten numbers with squad 4a and was read on 6 of 160 tracklets.

This pattern is what a classifier would produce if it had learned kit and number jointly, close to recognizing the players it was fitted on, with little transferable digit reading. It is one match, two squads and a post hoc cut. The leave-one-match-out folds below test the same prediction prospectively on four squads whose kit is absent from fitting and two whose kit is present.

### Leave-one-match-out folds

| Held-out match | Fitting tracklets | Same-match holdout tracklets | Fitting frame pool | Held-out known / unreadable | Held-out known tracklets whose number is absent from fitting |
|---|---:|---:|---:|---:|---:|
| 4 | 557 | 97 | 109,829 | 296 / 87 | 44 (numbers 15, 38, 44, 50, 75, 93) |
| 6 | 528 | 92 | 104,355 | 330 / 88 | 78 (numbers 18, 31, 33, 34, 35, 62) |
| 9 | 533 | 93 | 105,222 | 324 / 99 | 59 (numbers 2, 19, 23, 26, 40, 55, 56) |

A whole-number classifier cannot be right on 181 of 950 held-out known tracklets (19%), because their class never appears in fitting. Only 11 numbers occur in all three matches. This ceiling is a property of the output representation and the data, and it is reported separately from recognition errors.

| Held-out squad | Kit present in fitting matches | Known tracklets | Number present in fitting | Kit and number present together |
|---|---|---:|---:|---:|
| 4a | No | 149 | 106 | 0 |
| 4b | Yes, in game 9 | 147 | 146 | 96 |
| 6a | No | 164 | 132 | 0 |
| 6b | No | 166 | 120 | 0 |
| 9a | No | 163 | 117 | 0 |
| 9b | Yes, in game 4 | 161 | 148 | 127 |

### Limits of this audit

- Three matches and five kits. Any statement about kits rests on six squads.
- Kit identity comes from sampled crops and one unblinded reviewer. Goalkeepers wear different kits and are counted with their squad (four to seven known goalkeeper tracklets per match).
- Squad assignment follows the release's side tokens and inherits their errors.
- Players cannot be identified across matches from the metadata. Where two matches share a kit and numbers, the same people probably appear in both.
- The game 8 table is post hoc and conditional on that match.
- ImageNet pretraining exposure is outside this audit.

### Reproducing the audit

```sh
python scripts/audit_jersey_lomo.py /private/train-index.sqlite /private/tracking/train /private/metadata-hashes.json /private/game8-run /private/tracking/test results/jersey-game8-diagnosis-001/diagnostics.json /new/provenance.json
```
