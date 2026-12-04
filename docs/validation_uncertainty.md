# Sampling uncertainty for validation-replay-001

The ensemble recognized 20 of 34 no-foul incidents. A single no-foul decision changes recall by 2.94 percentage points. Its estimated recall of 58.8% has a 95% bootstrap interval of 41.2% to 73.5%.

| Fixed operating point (threshold 0.5) | Estimate | 95% interval |
|---|---:|---:|
| Balanced accuracy | 0.6694 | 0.5827–0.7524 |
| Macro F1 | 0.5550 | 0.5079–0.6019 |
| ROC-AUC (all thresholds) | 0.7093 | 0.6119–0.7966 |
| No-foul precision | 0.1754 | 0.1273–0.2243 |
| No-foul recall | 0.5882 | 0.4118–0.7353 |
| No-foul F1 | 0.2703 | 0.1974–0.3421 |
| No-foul average precision (all thresholds) | 0.2519 | 0.1540–0.4052 |
| Foul precision | 0.9529 | 0.9344–0.9705 |
| Foul recall | 0.7507 | 0.7056–0.7931 |
| Foul F1 | 0.8398 | 0.8091–0.8672 |
| Foul average precision (all thresholds) | 0.9603 | 0.9418–0.9758 |

Each bootstrap draw sampled 377 foul and 34 no-foul incidents with replacement within their observed classes. Each incident contributed its single fixed ensemble score and binary label. Camera views of one incident stayed together. Threshold-based metrics used the reference operating point for every draw. ROC-AUC counts ties as half a win. Average precision weights precision by the increase in recall at each distinct score for the indicated positive class.

The intervals use the 2.5th and 97.5th percentiles of 10,000 draws with seed 20261204. They estimate sampling variation under exchangeability of incidents within each label and condition on the validation class mix, the four fixed heads, and the observed labels. They do not quantify variation from retraining, annotation uncertainty, validation-based checkpoint selection or changes of competition. Shared matches may correlate incidents and narrow these intervals artificially. Match identifiers were unavailable for cluster resampling. Conclusions about generalization require a match-disjoint evaluation. All intervals are marginal, with no simultaneous coverage adjustment. [Machine-readable estimates](../results/validation-replay-001/uncertainty.json)

From the repository root, use NumPy 2.3.5 and a new output filename. The command verifies the accepted CSV fingerprint before resampling.

```sh
python scripts/validation_uncertainty.py runs/validation-replay-001/incidents.csv runs/uncertainty-check.json
python -m unittest discover -s tests -p test_validation_uncertainty.py
```
