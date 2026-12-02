# Evaluation — requests_v2.32_test

- Model: `saved_models/requests.afsgan.zip`
- Test data: `data/demo/requests_v2.32_test.csv`: 235 modules, 10 defective (4.3%)
- Cut-off: 0.159 (f1-optimal, model default)

## Metrics at the cut-off (95% bootstrap CI)

| Metric | Value | 95% CI |
|---|---:|---|
| accuracy | 0.604 | [0.540, 0.664] |
| precision | 0.081 | [0.030, 0.136] |
| recall | 0.800 | [0.500, 1.000] |
| f1 | 0.147 | [0.057, 0.235] |
| mcc | 0.162 | [0.026, 0.262] |
| auc | 0.763 | [0.573, 0.908] |
| pr_auc | 0.239 | [0.053, 0.502] |
| brier | 0.056 | [0.041, 0.072] |
| balanced_accuracy | 0.698 | [0.543, 0.814] |
| gmean | 0.690 | |
| specificity | 0.596 | |
| npv | 0.985 | |
| fpr | 0.404 | |
| fnr | 0.200 | |

Confusion matrix: TP 8, FP 91, FN 2, TN 134

## Compared with the model's cross-validated estimate

| Metric | CV estimate | This data | Difference |
|---|---:|---:|---:|
| accuracy | 0.739 | 0.604 | -0.135 |
| precision | 0.313 | 0.081 | -0.232 |
| recall | 0.570 | 0.800 | +0.230 |
| f1 | 0.401 | 0.147 | -0.254 |
| auc | 0.747 | 0.763 | +0.016 |
| mcc | 0.274 | 0.162 | -0.112 |

## Operating points

| Rule | Cut-off | Flagged | Recall (expected → actual) | Precision (expected → actual) | F1 | MCC |
|---|---:|---:|---|---|---:|---:|
| youden-optimal | 0.124 | 49% | 0.85 → 0.90 | 0.27 → 0.08 | 0.143 | 0.171 |
| mcc-optimal | 0.159 | 42% | 0.76 → 0.80 | 0.30 → 0.08 | 0.147 | 0.162 |
| f1-optimal | 0.159 | 42% | 0.76 → 0.80 | 0.30 → 0.08 | 0.147 | 0.162 |
| accuracy-optimal | 0.448 | 3% | 0.13 → 0.10 | 0.57 → 0.14 | 0.118 | 0.087 |
| gmean-optimal | 0.159 | 42% | 0.76 → 0.80 | 0.30 → 0.08 | 0.147 | 0.162 |
| target recall 50% | 0.237 | 24% | 0.50 → 0.50 | 0.33 → 0.09 | 0.152 | 0.129 |
| target recall 60% | 0.205 | 29% | 0.60 → 0.70 | 0.30 → 0.10 | 0.179 | 0.191 |
| target recall 70% | 0.172 | 39% | 0.71 → 0.80 | 0.30 → 0.09 | 0.157 | 0.176 |
| target recall 80% | 0.139 | 47% | 0.80 → 0.80 | 0.28 → 0.07 | 0.132 | 0.138 |
| target recall 90% | 0.086 | 60% | 0.90 → 0.90 | 0.24 → 0.06 | 0.118 | 0.127 |

## Effort-aware ranking (effort = `LOC_TOTAL`)

| Ranking | Recall@20% LOC | Popt | IFA | Recall@20% modules | Precision@20% modules |
|---|---:|---:|---:|---:|---:|
| Model (probability) | 0.300 | 0.575 | 0 | 0.500 | 0.106 |
| Model (risk per line) | 0.100 | 0.463 | 108 | 0.000 | 0.000 |
| Largest modules first | 0.200 | 0.617 | 4 | 0.900 | 0.191 |
| Smallest modules first | 0.000 | 0.381 | 159 | 0.000 | 0.000 |

Model (probability) Popt 95% CI [0.382, 0.767], Recall@20% LOC 95% CI [0.000, 0.571].

## Base learners

| Learner | ROC-AUC | PR-AUC |
|---|---:|---:|
| BiLSTM-T | 0.878 | 0.190 |
| XGBoost | 0.756 | 0.249 |
| RF | 0.724 | 0.200 |

Plots: `roc.png`, `pr_curve.png`, `calibration.png`, `confusion_matrix.png`, `effort_curve.png`.
