# Does the historical jersey recipe read numbers on a match it was not fitted on?

**Registered 5 December 2026 before any full fold was fitted.** This study refits the historical EfficientNet-B0 recipe three times from the same ImageNet initialization, each time holding out one of the three exposed matches. It asks how well the recipe reads numbers on the held-out match, and whether accuracy follows the kit exposure found in the provenance audit. The unit is one supplied player or goalkeeper tracklet. [Frozen settings](protocol.json) · [Provenance audit](provenance.md) · [Game 8 diagnosis](../jersey-game8-diagnosis-001/results.md)

The folds lie inside the release that the recovered classifier was fitted on. Their results are development evidence about the fitting recipe. They are not independent validation. Games 7 and 11 are not read. Game 8 is not scored by these models in this study.

### What ran before registration

- The provenance audit. It used labels, tracking annotations and JPEG digests and ran no classifier.
- Timing pilots on exposed fitting tracks, on CPU and on the GPU. They computed no accuracy.
- Smoke tests of the trainer on fold 6 with two epochs of 96 presentations. They exercise interruption, resume and refusal to overwrite, and print counts and array shapes only. The files of the first smoke run remain on the workstation because its clean-up step failed. Their accuracy fields have not been read.
- An earlier CPU draft of these settings (batch 32 with a scaled learning rate and a reduced epoch) was abandoned before any fit when a CUDA build of the same PyTorch release was installed.

### Folds and leakage controls

| Held-out match | Fitting matches | Fitting tracklets | Same-match holdout tracklets | Held-out known / unreadable |
|---|---|---:|---:|---:|
| 4 | 6 and 9 | 557 | 97 | 296 / 87 |
| 6 | 4 and 9 | 528 | 92 | 330 / 88 |
| 9 | 4 and 6 | 533 | 93 | 324 / 99 |

Only players and goalkeepers are eligible. Fitting uses known-number tracklets. The same-match holdout is 15% of the known tracklets of each match, chosen once by SHA-256 rank, so a match contributes the same holdout tracklets to both folds that fit on it. It measures the condition the historical run reported, where the same players in the same kit appear on both sides. It is not used to select anything.

The trainer refuses to start unless all of these hold:

- No match, source clip, tracklet or JPEG digest is shared between the fitting data and the held-out match, or between fitting and the same-match holdout.
- Fitting data contain no unreadable label and no ball or other non-player track.
- The roster, these settings and the initialization file match the hashes in the published provenance.

Each fold starts from the torchvision `IMAGENET1K_V1` weights (SHA-256 `7f5810bc…4934`). The recovered jersey checkpoint is never loaded, because it has seen all three matches. No features, statistics or weights pass between folds. A saved fold can only be resumed under an identical specification.

Match-disjoint is not kit-disjoint. Squads 4b and 9b wear the same kit and share 11 numbers, so folds 4 and 9 each hold out one squad whose kit, and probably players, remain in fitting. The other four held-out squads wear kits absent from their fitting matches. The analysis uses this contrast.

### Fitting recipe

| Component | Historical run | This study |
|---|---|---|
| Model and initialization | EfficientNet-B0, `IMAGENET1K_V1`, dropout 0.4, 100-way head | Same. Head initialized with seed 42 |
| Input and augmentation | 256×128, the transform chain in the provenance audit | Same chain, same order and parameters |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001, label smoothing 0.1 | Same |
| Batch and precision | 256, bfloat16 autocast on CUDA | Same |
| Schedule | Cosine over 50 epochs, stepped per epoch | Same, stopped after epoch 15 |
| Sampling | Inverse class-frequency frame sampling with replacement | Same |
| Tracks | All known-number folders, including 60 ball and 3 other folders | Known-number players and goalkeepers only |
| Frames | A fresh random draw of at most 200 frames per folder each epoch | A fixed pool of at most 200 rank-uniform frames per tracklet, read once |
| Epoch | One draw of the pool size: 171,314 presentations, 670 steps | 106,496 presentations, 416 full batches |
| Stopping | Best holdout frame accuracy with patience 12. The recovered checkpoint is epoch 15 | Fixed at 15 epochs. No selection |

### Deviations and what they could change

1. **No balls.** The release labels ball tracks as numbers 1 and 2. Excluding them removes non-jersey images from classes 1 and 2.
2. **Fixed frame pool.** A tracklet contributes the same frames in every epoch, which bounds archive reads and memory. Long tracklets show less frame variety than in the historical run. Augmentation is unchanged.
3. **Epoch size.** An epoch here is the mean fitting pool of the three folds, rounded to full batches and equal across folds. Two matches without balls or holdout give a smaller pool, so 15 epochs are 6,240 optimizer steps against about 10,035 in the historical run at its selected epoch. The learning rate at each epoch is the same.
4. **No model selection.** The historical run chose its epoch on the holdout it reported. Here every fold stops at epoch 15. Per-epoch curves on the holdout and the held-out match are logged and reported as description only.
5. **Batch normalization.** Batches are 256 as in the historical run, with no gradient accumulation, so batch statistics are computed as before. Every batch is full.
6. **Reproducibility.** Sampling order is seeded per fold and epoch. Augmentation runs in loader worker processes with seeded streams, and a resumed fold continues with new streams. cuDNN autotuning and bfloat16 kernels are enabled as in the historical run, so repeated runs are not expected to agree bit for bit.

### Compute and pilot

Fitting runs on an NVIDIA RTX 5070 Ti Laptop GPU (12 GB, driver 617.14) with PyTorch 2.7.0 and torchvision 0.22.0 built for CUDA 12.8, the same releases as the earlier CPU work, installed in a separate package directory. The build includes the GPU's architecture (`sm_120`). GPU matrix and convolution results matched the CPU to rounding, and loss fell with finite gradients over 12 optimizer steps on random input.

| Timing pilot on exposed fitting tracks, batch 256, bfloat16 | Result |
|---|---:|
| Optimizer step alone | 1,537 images/s |
| With decoding and augmentation, six loader workers | 1,411 images/s |
| With decoding and augmentation, ten loader workers | 1,400 images/s |
| Peak GPU memory allocated / reserved | 7.2 / 7.9 GB |

Batch 256 fits without gradient accumulation. A batch of 512 filled the 12 GB and stalled, so it was stopped. Throughput is limited by the model, not by data preparation. Each loader worker commits about 1.5 GB of system memory on this 15.4 GB machine, and six workers left 0.7 GB of physical memory free. The study therefore uses four workers, which the pilot did not time. Each epoch logs its measured rate.

At the pilot rate an epoch of 106,496 presentations takes about 75 seconds. The estimate is 25 to 35 minutes per fold including per-epoch scoring, and about 1.5 hours for the three folds run one after another in a single process. After every epoch the trainer saves the weights, the resumable optimizer and schedule state, and the epoch log.

### Outcomes

**Primary.** Top-1 on known-number held-out tracklets from five rank-uniform frames and mean probability, with no threshold, at epoch 15. It is reported for each of the six held-out squads and by exposure: whether the tracklet's kit, its number, and the two together occur in that fold's fitting tracklets.

**Secondary.** The same for one midpoint frame and 25 rank-uniform frames, top-3, top-5 and top-10, the same-match holdout, five-frame accuracy on the fitting tracklets, and per-epoch curves. A whole-number classifier cannot be right on the 181 held-out known tracklets whose number is absent from fitting. Results are given with and without them.

Held-out unreadable tracklets are scored and their logits kept privately for the later readability study. No readability result belongs to this study.

### Adequacy gate and predictions

A fold counts as an adequate refit only if its five-frame top-1 on the same-match holdout is at least 80% at epoch 15. The historical run reported 84.66% frame accuracy and 141 of 153 tracklets on a comparable holdout. A fold below the gate is reported as under-fitted, and its held-out result is not read as evidence about match shift. The settings are not changed to pass the gate. Any different budget is a new run under a new ID.

The audit suggested that the recovered classifier learned kit and number together. If the recipe itself behaves that way, then on adequate folds:

- On the four squads whose kit is absent from fitting (4a, 6a, 6b, 9a), five-frame top-1 on tracklets whose number is present in fitting will be below 20%.
- On squads 4b and 9b, tracklets whose kit and number occur together in fitting will be read above 70%.

Both holding supports that account for this recipe on these matches. Kit-absent accuracy at or above 50% contradicts it. Anything else is reported as mixed. These cut-offs are study design choices fixed before fitting. They describe six squads and carry no statistical guarantee.

### Reporting

Every fold is reported, including an under-fitted or failed one. Counts are given with denominators. Tracklets of one player are correlated and there are six held-out squads, so no interval or significance test is planned. Public outputs are per-fold aggregate counts, curves and cost. Weights, logits, crops and per-tracklet predictions stay on the research workstation.
