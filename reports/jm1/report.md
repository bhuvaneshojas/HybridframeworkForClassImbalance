# Evaluation — jm1

- Model: `saved_models/kc1.afsgan.zip`
- Test data: `data/raw/jm1.arff`: 10878 modules, 2102 defective (19.3%)
- Cut-off: 0.280 (f1-optimal, model default)

## Metrics at the cut-off (95% bootstrap CI)

| Metric | Value | 95% CI |
|---|---:|---|
| accuracy | 0.601 | [0.592, 0.609] |
| precision | 0.260 | [0.247, 0.273] |
| recall | 0.576 | [0.556, 0.596] |
| f1 | 0.358 | [0.343, 0.373] |
| mcc | 0.146 | [0.126, 0.164] |
| auc | 0.646 | [0.632, 0.658] |
| pr_auc | 0.292 | [0.277, 0.310] |
| brier | 0.165 | [0.161, 0.168] |
| balanced_accuracy | 0.591 | [0.580, 0.603] |
| gmean | 0.591 | |
| specificity | 0.607 | |
| npv | 0.857 | |
| fpr | 0.393 | |
| fnr | 0.424 | |

Confusion matrix: TP 1211, FP 3452, FN 891, TN 5324

## Compared with the model's cross-validated estimate

| Metric | CV estimate | This data | Difference |
|---|---:|---:|---:|
| accuracy | 0.803 | 0.601 | -0.202 |
| precision | 0.404 | 0.260 | -0.145 |
| recall | 0.589 | 0.576 | -0.012 |
| f1 | 0.474 | 0.358 | -0.116 |
| auc | 0.820 | 0.646 | -0.174 |
| mcc | 0.372 | 0.146 | -0.227 |

## Operating points

| Rule | Cut-off | Flagged | Recall (expected → actual) | Precision (expected → actual) | F1 | MCC |
|---|---:|---:|---|---|---:|---:|
| youden-optimal | 0.154 | 72% | 0.81 → 0.86 | 0.31 → 0.23 | 0.362 | 0.149 |
| mcc-optimal | 0.318 | 36% | 0.50 → 0.51 | 0.48 → 0.27 | 0.353 | 0.148 |
| f1-optimal | 0.280 | 43% | 0.57 → 0.58 | 0.44 → 0.26 | 0.358 | 0.146 |
| accuracy-optimal | 0.438 | 20% | 0.27 → 0.34 | 0.60 → 0.32 | 0.327 | 0.161 |
| gmean-optimal | 0.154 | 72% | 0.81 → 0.86 | 0.31 → 0.23 | 0.362 | 0.149 |
| target recall 50% | 0.316 | 36% | 0.50 → 0.51 | 0.48 → 0.27 | 0.353 | 0.147 |
| target recall 60% | 0.256 | 51% | 0.60 → 0.70 | 0.40 → 0.26 | 0.383 | 0.183 |
| target recall 70% | 0.196 | 64% | 0.70 → 0.80 | 0.34 → 0.24 | 0.375 | 0.171 |
| target recall 80% | 0.159 | 71% | 0.80 → 0.85 | 0.32 → 0.23 | 0.365 | 0.154 |
| target recall 90% | 0.095 | 80% | 0.90 → 0.91 | 0.26 → 0.22 | 0.352 | 0.129 |

## Effort-aware ranking (effort = `LOC_TOTAL`)

| Ranking | Recall@20% LOC | Popt | IFA | Recall@20% modules | Precision@20% modules |
|---|---:|---:|---:|---:|---:|
| Model (probability) | 0.109 | 0.371 | 0 | 0.332 | 0.320 |
| Model (risk per line) | 0.312 | 0.628 | 2 | 0.093 | 0.090 |
| Largest modules first | 0.065 | 0.336 | 0 | 0.423 | 0.409 |
| Smallest modules first | 0.350 | 0.668 | 23 | 0.074 | 0.072 |

Model (probability) Popt 95% CI [0.357, 0.385], Recall@20% LOC 95% CI [0.095, 0.121].

## Base learners

| Learner | ROC-AUC | PR-AUC |
|---|---:|---:|
| BiLSTM-T | 0.631 | 0.328 |
| XGBoost | 0.644 | 0.281 |
| RF | 0.642 | 0.282 |

Plots: `roc.png`, `pr_curve.png`, `calibration.png`, `confusion_matrix.png`, `effort_curve.png`.
