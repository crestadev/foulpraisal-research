# Validation predictions, confidence and errors

**Completed · validation-analysis-001 · 4 December 2026.** The unit of analysis is one incident in the 411-row accepted validation replay. Every row contributes once. None of the heads was refit or rerun. The reference decision is foul when the arithmetic mean of the four foul scores is at least 0.50.

## Classification at the reference threshold

| Manifest label | Support | Predicted in class | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| No foul | 34 | 114 | 0.175 | 0.588 | 0.270 | 0.252 |
| Foul | 377 | 297 | 0.953 | 0.751 | 0.840 | 0.960 |

Balanced accuracy was 0.6694, macro F1 was 0.5550 and ROC-AUC was 0.7093. Foul prevalence was 91.7%, which helps explain why foul precision can exceed 95% even as the ensemble misses 94 fouls. The precision–recall figure uses each class in turn as positive and marks its prevalence. Average precision weights precision by each increase in recall. [Classification report](../results/validation-analysis-001/classification-report.csv) · [Confusion matrix](../results/validation-analysis-001/confusion-matrix.png) · [ROC curve](../results/validation-analysis-001/roc.png) · [Precision–recall curves](../results/validation-analysis-001/precision-recall.png)

## Confidence and head disagreement

The median foul score was 0.758 for actual fouls (interquartile range 0.502–0.937) and 0.471 for no-foul incidents (0.224–0.771). The distributions overlap across the decision boundary. Using the score assigned to the predicted class as confidence, the median was 0.859 on the 303 correct decisions and 0.660 on the 108 errors. Of the 137 predictions with confidence at least 0.90, six were wrong. These scores have not been calibrated on a separate cohort. [Score distributions](../results/validation-analysis-001/score-distributions.png)

At 0.50 the four heads split their votes on 181/411 incidents (44.0%), including 52 two–two ties. The ensemble still uses its mean probability in tied cases. Across all six head pairs, differing decisions ranged from 86/411 (seeds 3407 and 7) to 121/411 (seeds 42 and 7). Their mean absolute probability differences ranged from 0.196 to 0.222. Error rates were 68/181 (37.6%) with split votes and 40/230 (17.4%) with unanimous votes. All heads use features from the same encoder, so unanimity can reflect shared mistakes. [Pairwise measurements and distributions](../results/validation-analysis-001/analysis.json)

## View count and recognition

| Camera views | Incidents | No-foul correct / support | Foul correct / support | Balanced accuracy | Macro F1 |
|---:|---:|---:|---:|---:|---:|
| 2 | 292 | 16 / 27 | 192 / 265 | 0.659 | 0.548 |
| 3 | 90 | 4 / 6 | 71 / 84 | 0.756 | 0.626 |
| 4 | 29 | 0 / 1 | 20 / 28 | 0.357 | 0.408 |

Three-view incidents had the highest observed balanced accuracy. Only one four-view incident carried a no-foul label, and it was missed. Correcting that one decision would change four-view balanced accuracy by 0.50. These are different incidents with different class mixes. Measuring the marginal value of another camera would require evaluating subsets of views of the same incidents.

## Incorrect predictions

| Error | Incidents | Median confidence in wrong decision | Split head votes | Confidence ≥ 0.90 |
|---|---:|---:|---:|---:|
| Actual foul called no foul | 94 | 0.629 | 59 | 3 |
| Actual no foul called foul | 14 | 0.801 | 9 | 3 |

Missed fouls made up 94 of the 114 no-foul predictions, which accounts for the low no-foul precision. False foul calls were less frequent but had higher median confidence. The private review file contains all 108 errors, sorted by confidence, with incident ID, original label, view count, ensemble score, four head scores and vote count. Match identity, timing, visual cause and annotation ambiguity remain unverified from the cached scores. Once authorized footage is available, the six high-confidence errors provide a bounded first review set covering both directions of error.

## Exploratory validation threshold sensitivity

The same labels and scores were evaluated at 19 thresholds from 0.05 to 0.95, in steps of 0.05. Each threshold applies to the foul score. Classifying more incidents as no foul increases no-foul recall while losing true fouls.

| Foul threshold | No-foul recall | Foul recall | Balanced accuracy | Macro F1 |
|---:|---:|---:|---:|---:|
| 0.30 | 0.353 | 0.910 | 0.631 | 0.612 |
| **0.50 (reference)** | **0.588** | **0.751** | **0.669** | **0.555** |
| 0.75 | 0.735 | 0.509 | 0.622 | 0.435 |
| 0.80 | 0.794 | 0.448 | 0.621 | 0.406 |

On this grid, 0.50 gave the highest balanced accuracy and 0.30 the highest macro F1. This sensitivity analysis reuses the validation labels. Any proposed operating point needs a prespecified objective and an independent evaluation before a performance claim. The accepted replay retains 0.50. [Full validation sweep](../results/validation-analysis-001/validation-thresholds.csv)

## Reproduction

Use Python 3.12 with NumPy 2.3.5, scikit-learn 1.8.0 and Matplotlib 3.10.8. Run from the research repository with the accepted private CSV. The command verifies the input digest and creates new outputs. Use fresh output names on each run.

```sh
python scripts/analyze_replay.py runs/validation-replay-001/incidents.csv results/validation-analysis-repeat outputs/validation-analysis-repeat-errors.csv
```

The tracked outputs contain aggregates and figures. The incident review queue from this run is at `outputs/validation-analysis-001-errors.csv` on the research machine.
