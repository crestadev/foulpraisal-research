# Four-head V7c validation replay

**3 December 2026.** Could the four recovered heads score every incident in the historic validation manifest? We expected fully populated four-view inputs to fail in the historical comparison path because cached features retain half precision. Padding shorter inputs with float32 zeros promotes their stacked tensors to float32.

The replay used the original model definition from the private archive, verified its source hash, loaded four hash-checked state dictionaries on CPU, and ran each head in evaluation mode. It grouped the 970 cached features by incident, sorted views by clip name, masked padding, explicitly converted features to float32 and averaged four foul probabilities. The threshold was fixed at 0.5 before inference. The manifest supplied the labels. There was no training, augmentation or threshold tuning.

| Manifest cohort | Scored | Correct / support | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| No foul | 34 | 20 / 34 | 0.1754 | 0.5882 | 0.2703 | 0.2519 |
| Foul | 377 | 283 / 377 | 0.9529 | 0.7507 | 0.8398 | 0.9603 |

Balanced accuracy was 0.6694, macro F1 was 0.5550 and ROC-AUC was 0.7093. The model predicted no foul 114 times, including 94 incidents labeled foul. All 411 incidents produced finite scores from all four heads. The full manifest contains only 34 no-foul incidents.

Running the first head before float conversion reproduced the historical Half/Float exception on all 29 four-view incidents, including actions 46, 47 and 83 named in the old log. All 292 two-view and 90 three-view incidents passed that check. The corrected path scored all 29. The original comparison covered a filtered cohort and named only three failures. Attribution of the other 22 historical failures and a paired VARS difference remain unresolved. Raw videos and original annotations are needed to validate cohort membership and rerun VARS.

## Reproduction

Use Python 3.12 with PyTorch 2.7.0 CPU and the audited AI archive. From the research repository run the following command with a new output directory for each replay.

```sh
python scripts/replay_validation.py /path/to/ai runs/validation-replay-002
```

The private run directory contains `incidents.csv` with incident IDs, labels, per-seed probabilities, ensemble decisions and failure diagnostics. It also contains `summary.json` with checkpoint, manifest, source and script fingerprints and runtime details, plus `feature_hashes.json` covering every input. The recorded CSV SHA-256 is `c7775f97cbdc3001b171361f1316036bf40d61c6aa0e511de61a8a99cecdaf2f`. A separate read-back checked IDs and labels against the manifest and checked thresholds and four-head averages for every row.
