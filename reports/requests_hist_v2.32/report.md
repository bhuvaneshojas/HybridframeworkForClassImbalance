# Evaluation — requests_hist_v2.32_test

- Model: `saved_models/requests_hist.afsgan.zip`
- Test data: `data/demo/requests_hist_v2.32_test.csv`: 235 modules, 10 defective (4.3%)
- Cut-off: 0.519 (accuracy-optimal, model default)

## Metrics at the cut-off (95% bootstrap CI)

| Metric | Value | 95% CI |
|---|---:|---|
| accuracy | 0.945 | [0.915, 0.970] |
| precision | 0.000 | [0.000, 0.000] |
| recall | 0.000 | [0.000, 0.000] |
| f1 | 0.000 | [0.000, 0.000] |
| mcc | -0.024 | [-0.039, 0.000] |
| auc | 0.704 | [0.570, 0.828] |
| pr_auc | 0.078 | [0.036, 0.157] |
| brier | 0.065 | [0.049, 0.081] |
| balanced_accuracy | 0.493 | [0.485, 0.500] |
| gmean | 0.000 | |
| specificity | 0.987 | |
| npv | 0.957 | |
| fpr | 0.013 | |
| fnr | 1.000 | |

Confusion matrix: TP 0, FP 3, FN 10, TN 222

Accuracy in context: always predicting 'clean' would score 0.957; the model scores 0.945 (-0.013) while catching 0% of defective modules.

## Compared with the model's cross-validated estimate

| Metric | CV estimate | This data | Difference |
|---|---:|---:|---:|
| accuracy | 0.860 | 0.945 | +0.085 |
| precision | 0.650 | 0.000 | -0.650 |
| recall | 0.257 | 0.000 | -0.257 |
| f1 | 0.344 | 0.000 | -0.344 |
| auc | 0.852 | 0.704 | -0.148 |
| mcc | 0.331 | -0.024 | -0.355 |

## Operating points

| Rule | Cut-off | Flagged | Recall (expected → actual) | Precision (expected → actual) | F1 | MCC |
|---|---:|---:|---|---|---:|---:|
| youden-optimal | 0.106 | 55% | 0.90 → 0.80 | 0.34 → 0.06 | 0.114 | 0.105 |
| mcc-optimal | 0.194 | 34% | 0.76 → 0.60 | 0.42 → 0.08 | 0.135 | 0.118 |
| f1-optimal | 0.194 | 34% | 0.76 → 0.60 | 0.42 → 0.08 | 0.135 | 0.118 |
| accuracy-optimal | 0.519 | 1% | 0.31 → 0.00 | 0.64 → 0.00 | 0.000 | -0.024 |
| gmean-optimal | 0.145 | 43% | 0.83 → 0.80 | 0.38 → 0.08 | 0.144 | 0.158 |
| target recall 50% | 0.373 | 8% | 0.50 → 0.10 | 0.53 → 0.05 | 0.069 | 0.015 |
| target recall 60% | 0.297 | 14% | 0.60 → 0.20 | 0.47 → 0.06 | 0.091 | 0.033 |
| target recall 70% | 0.214 | 29% | 0.71 → 0.60 | 0.42 → 0.09 | 0.156 | 0.147 |
| target recall 80% | 0.153 | 42% | 0.80 → 0.80 | 0.38 → 0.08 | 0.147 | 0.162 |
| target recall 90% | 0.106 | 55% | 0.90 → 0.80 | 0.34 → 0.06 | 0.114 | 0.105 |

## Confident mode (answers only when sure; the rest is 'uncertain')

| Target | Answered (expected → actual) | Accuracy on answered | Defects among 'uncertain' |
|---|---|---:|---:|
| 90% | 89% → 92% | 0.958 | 10% |
| 95% | 68% → 58% | 0.985 | 80% |

## Effort-aware ranking (effort = `LOC_TOTAL`)

| Ranking | Recall@20% LOC | Popt | IFA | Recall@20% modules | Precision@20% modules |
|---|---:|---:|---:|---:|---:|
| Model (probability) | 0.100 | 0.544 | 18 | 0.400 | 0.085 |
| Model (risk per line) | 0.100 | 0.435 | 103 | 0.000 | 0.000 |
| Largest modules first | 0.200 | 0.617 | 4 | 0.900 | 0.191 |
| Smallest modules first | 0.000 | 0.381 | 159 | 0.000 | 0.000 |

Model (probability) Popt 95% CI [0.378, 0.713], Recall@20% LOC 95% CI [0.000, 0.385].

## Base learners

| Learner | ROC-AUC | PR-AUC |
|---|---:|---:|
| BiLSTM-T | 0.672 | 0.067 |
| XGBoost | 0.718 | 0.090 |
| RF | 0.670 | 0.067 |

Plots: `roc.png`, `pr_curve.png`, `calibration.png`, `confusion_matrix.png`, `effort_curve.png`.
