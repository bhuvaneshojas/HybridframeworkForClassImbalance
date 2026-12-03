# AFS-GAN + BiLSTM-T + Meta-Learner — results (threshold criterion: f1)

## 0. Accuracy in context

Most modules are clean, so a model that always answers "clean" already scores the defect-free share as accuracy while finding no defects. Read accuracy together with the share of defective modules caught (recall).

| Dataset | Defective | Always "clean" accuracy | Accuracy mode: accuracy | gain | defects caught | F1 mode: accuracy | defects caught |
|---|---|---|---|---|---|---|---|
| CM1 | 9.5% | 0.905 | 0.895 | -0.010 | 2% | 0.818 | 53% |
| JM1 | 19.3% | 0.807 | 0.816 | +0.010 | 14% | 0.746 | 59% |
| KC1 | 15.4% | 0.846 | 0.858 | +0.012 | 24% | 0.803 | 59% |
| PC1 | 6.9% | 0.931 | 0.938 | +0.006 | 15% | 0.908 | 49% |
| MC2 | 32.3% | 0.677 | 0.714 | +0.037 | 37% | 0.634 | 75% |
| **Avg** | 16.7% | 0.833 | **0.844** | +0.011 | 18% | 0.782 | 59% |

## 1. Pooled out-of-fold metrics (95% bootstrap CI)

| Dataset | Accuracy | Precision | Recall | F1 | MCC | AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| CM1 | 0.818 (0.78–0.85) | 0.266 (0.18–0.36) | 0.521 (0.36–0.66) | 0.352 (0.24–0.45) | 0.279 (0.16–0.38) | 0.790 (0.72–0.85) | 0.270 (0.19–0.40) | 0.079 (0.06–0.10) |
| JM1 | 0.746 (0.74–0.75) | 0.394 (0.38–0.41) | 0.588 (0.57–0.61) | 0.472 (0.46–0.49) | 0.324 (0.31–0.34) | 0.759 (0.75–0.77) | 0.451 (0.43–0.47) | 0.132 (0.13–0.14) |
| KC1 | 0.803 (0.79–0.82) | 0.405 (0.36–0.45) | 0.588 (0.53–0.64) | 0.479 (0.44–0.52) | 0.373 (0.32–0.42) | 0.818 (0.79–0.84) | 0.455 (0.41–0.52) | 0.105 (0.10–0.11) |
| PC1 | 0.908 (0.89–0.92) | 0.370 (0.28–0.46) | 0.487 (0.37–0.59) | 0.420 (0.33–0.51) | 0.376 (0.28–0.47) | 0.884 (0.84–0.92) | 0.441 (0.33–0.55) | 0.049 (0.04–0.06) |
| MC2 | 0.634 (0.56–0.71) | 0.459 (0.35–0.56) | 0.750 (0.63–0.87) | 0.569 (0.47–0.66) | 0.307 (0.17–0.45) | 0.706 (0.61–0.79) | 0.601 (0.48–0.72) | 0.191 (0.16–0.22) |

## 2. Mean ± sample std over folds

| Dataset | Accuracy | Precision | Recall | F1 | AUC | MCC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|
| CM1 | 0.818 ± 0.074 | 0.284 ± 0.201 | 0.525 ± 0.278 | 0.350 ± 0.199 | 0.795 ± 0.096 | 0.288 ± 0.224 | 0.151 ± 0.090 | 0.475 ± 0.278 |
| JM1 | 0.746 ± 0.022 | 0.396 ± 0.030 | 0.589 ± 0.055 | 0.472 ± 0.024 | 0.760 ± 0.017 | 0.325 ± 0.033 | 0.217 ± 0.035 | 0.411 ± 0.055 |
| KC1 | 0.803 ± 0.023 | 0.404 ± 0.044 | 0.589 ± 0.139 | 0.474 ± 0.071 | 0.820 ± 0.047 | 0.372 ± 0.081 | 0.158 ± 0.040 | 0.411 ± 0.139 |
| PC1 | 0.908 ± 0.029 | 0.385 ± 0.152 | 0.486 ± 0.168 | 0.424 ± 0.152 | 0.889 ± 0.056 | 0.381 ± 0.165 | 0.061 ± 0.025 | 0.514 ± 0.168 |
| MC2 | 0.634 ± 0.086 | 0.460 ± 0.113 | 0.747 ± 0.247 | 0.557 ± 0.137 | 0.714 ± 0.194 | 0.322 ± 0.188 | 0.421 ± 0.170 | 0.253 ± 0.247 |
| **Avg** | **0.782** | **0.386** | **0.587** | **0.455** | **0.796** | **0.338** | **0.201** | **0.413** |

## 3. Comparison (pooled out-of-fold; fold means if pooled is unavailable)

| Dataset | Model | Accuracy | Precision | Recall | F1 | AUC | MCC |
|---|---|---|---|---|---|---|---|
| CM1 | AFS-GAN+BiLSTM-T (Ours) | 0.818 | 0.266 | 0.521 | 0.352 | 0.790 | 0.279 |
| CM1 | BiLSTM-T | 0.808 | 0.253 | 0.521 | 0.340 | 0.785 | 0.265 |
| CM1 | XGBoost | 0.830 | 0.284 | 0.521 | 0.368 | 0.766 | 0.296 |
| CM1 | RF | 0.792 | 0.206 | 0.417 | 0.276 | 0.770 | 0.185 |
| CM1 | RF+SMOTE | 0.735 | 0.188 | 0.542 | 0.280 | 0.773 | 0.195 |
| JM1 | AFS-GAN+BiLSTM-T (Ours) | 0.746 | 0.394 | 0.588 | 0.472 | 0.759 | 0.324 |
| JM1 | BiLSTM-T | 0.707 | 0.346 | 0.580 | 0.433 | 0.719 | 0.268 |
| JM1 | XGBoost | 0.717 | 0.361 | 0.600 | 0.451 | 0.742 | 0.292 |
| JM1 | RF | 0.743 | 0.386 | 0.560 | 0.457 | 0.747 | 0.305 |
| JM1 | RF+SMOTE | 0.752 | 0.399 | 0.563 | 0.467 | 0.761 | 0.319 |
| KC1 | AFS-GAN+BiLSTM-T (Ours) | 0.803 | 0.405 | 0.588 | 0.479 | 0.818 | 0.373 |
| KC1 | BiLSTM-T | 0.738 | 0.327 | 0.658 | 0.437 | 0.798 | 0.321 |
| KC1 | XGBoost | 0.796 | 0.386 | 0.548 | 0.453 | 0.802 | 0.340 |
| KC1 | RF | 0.805 | 0.403 | 0.545 | 0.463 | 0.797 | 0.354 |
| KC1 | RF+SMOTE | 0.809 | 0.417 | 0.603 | 0.493 | 0.826 | 0.390 |
| PC1 | AFS-GAN+BiLSTM-T (Ours) | 0.908 | 0.370 | 0.487 | 0.420 | 0.884 | 0.376 |
| PC1 | BiLSTM-T | 0.861 | 0.240 | 0.474 | 0.319 | 0.835 | 0.268 |
| PC1 | XGBoost | 0.894 | 0.336 | 0.553 | 0.418 | 0.875 | 0.377 |
| PC1 | RF | 0.916 | 0.409 | 0.500 | 0.450 | 0.880 | 0.407 |
| PC1 | RF+SMOTE | 0.911 | 0.400 | 0.579 | 0.473 | 0.898 | 0.435 |
| MC2 | AFS-GAN+BiLSTM-T (Ours) | 0.634 | 0.459 | 0.750 | 0.569 | 0.706 | 0.307 |
| MC2 | BiLSTM-T | 0.571 | 0.395 | 0.615 | 0.481 | 0.666 | 0.155 |
| MC2 | XGBoost | 0.683 | 0.507 | 0.731 | 0.598 | 0.716 | 0.367 |
| MC2 | RF | 0.634 | 0.455 | 0.673 | 0.543 | 0.704 | 0.269 |
| MC2 | RF+SMOTE | 0.534 | 0.388 | 0.769 | 0.516 | 0.705 | 0.186 |

## 4. Effort-aware ranking (effort = lines of code; pooled out-of-fold)

Recall@20% LOC = share of defective modules found after reviewing 20% of all lines; Popt = 1 for the optimal order, 0.5 ≈ random. A model should beat the size baselines.

| Dataset | Ranking | Recall@20% LOC | Popt | IFA | Recall@20% modules |
|---|---|---|---|---|---|
| CM1 | AFS-GAN+BiLSTM-T (Ours) | 0.229 | 0.546 (0.46–0.64) | 1 | 0.542 |
| CM1 | AFS-GAN+BiLSTM-T risk/LOC | 0.354 | 0.658 | 1 | 0.229 |
| CM1 | RF+SMOTE | 0.250 | 0.552 | 0 | 0.479 |
| CM1 | Largest modules first | 0.081 | 0.410 | 1 | 0.500 |
| CM1 | Smallest modules first | 0.265 | 0.590 | 89 | 0.021 |
| JM1 | AFS-GAN+BiLSTM-T (Ours) | 0.120 | 0.427 (0.41–0.44) | 0 | 0.469 |
| JM1 | AFS-GAN+BiLSTM-T risk/LOC | 0.390 | 0.697 | 3 | 0.176 |
| JM1 | RF+SMOTE | 0.170 | 0.470 | 0 | 0.468 |
| JM1 | Largest modules first | 0.065 | 0.336 | 0 | 0.423 |
| JM1 | Smallest modules first | 0.350 | 0.668 | 23 | 0.074 |
| KC1 | AFS-GAN+BiLSTM-T (Ours) | 0.160 | 0.485 (0.45–0.52) | 2 | 0.566 |
| KC1 | AFS-GAN+BiLSTM-T risk/LOC | 0.385 | 0.685 | 11 | 0.188 |
| KC1 | RF+SMOTE | 0.240 | 0.550 | 0 | 0.572 |
| KC1 | Largest modules first | 0.092 | 0.367 | 0 | 0.486 |
| KC1 | Smallest modules first | 0.326 | 0.633 | 303 | 0.009 |
| PC1 | AFS-GAN+BiLSTM-T (Ours) | 0.408 | 0.726 (0.67–0.78) | 0 | 0.763 |
| PC1 | AFS-GAN+BiLSTM-T risk/LOC | 0.505 | 0.796 | 1 | 0.434 |
| PC1 | RF+SMOTE | 0.500 | 0.756 | 0 | 0.763 |
| PC1 | Largest modules first | 0.171 | 0.420 | 0 | 0.447 |
| PC1 | Smallest modules first | 0.303 | 0.579 | 79 | 0.092 |
| MC2 | AFS-GAN+BiLSTM-T (Ours) | 0.177 | 0.468 (0.38–0.57) | 0 | 0.365 |
| MC2 | AFS-GAN+BiLSTM-T risk/LOC | 0.522 | 0.765 | 2 | 0.154 |
| MC2 | RF+SMOTE | 0.105 | 0.407 | 0 | 0.385 |
| MC2 | Largest modules first | 0.062 | 0.233 | 1 | 0.346 |
| MC2 | Smallest modules first | 0.468 | 0.767 | 9 | 0.096 |

## 5. Ours vs RF+SMOTE, paired over folds

Nadeau–Bengio corrected resampled t-test (accounts for overlapping CV training sets) and Wilcoxon signed-rank test; p < 0.05 = significant.

| Dataset | Metric | Mean diff | Corrected t p | Wilcoxon p |
|---|---|---|---|---|
| CM1 | f1 | +0.076 | 0.311 | 0.0938 |
| CM1 | mcc | +0.090 | 0.293 | 0.145 |
| CM1 | auc | +0.018 | 0.602 | 0.432 |
| CM1 | accuracy | +0.083 | 0.0263 * | 0.00391 |
| CM1 | popt | -0.013 | 0.822 | 1 |
| CM1 | recall_at_20_effort | -0.010 | 0.926 | 0.75 |
| JM1 | f1 | +0.005 | 0.576 | 0.492 |
| JM1 | mcc | +0.006 | 0.688 | 0.492 |
| JM1 | auc | -0.002 | 0.653 | 0.084 |
| JM1 | accuracy | -0.006 | 0.556 | 0.297 |
| JM1 | popt | -0.042 | 2.17e-06 * | 0.00195 |
| JM1 | recall_at_20_effort | -0.044 | 0.00131 * | 0.00195 |
| KC1 | f1 | -0.016 | 0.599 | 0.625 |
| KC1 | mcc | -0.019 | 0.605 | 0.625 |
| KC1 | auc | -0.007 | 0.447 | 0.432 |
| KC1 | accuracy | -0.006 | 0.766 | 0.883 |
| KC1 | popt | -0.066 | 0.0104 * | 0.00195 |
| KC1 | recall_at_20_effort | -0.080 | 0.0465 * | 0.00195 |
| PC1 | f1 | -0.046 | 0.524 | 0.084 |
| PC1 | mcc | -0.053 | 0.505 | 0.084 |
| PC1 | auc | -0.011 | 0.632 | 0.492 |
| PC1 | accuracy | -0.004 | 0.769 | 0.508 |
| PC1 | popt | -0.025 | 0.45 | 0.131 |
| PC1 | recall_at_20_effort | -0.031 | 0.697 | 0.158 |
| MC2 | f1 | +0.053 | 0.376 | 0.186 |
| MC2 | mcc | +0.125 | 0.324 | 0.123 |
| MC2 | auc | -0.004 | 0.937 | 0.859 |
| MC2 | accuracy | +0.101 | 0.204 | 0.043 |
| MC2 | popt | +0.026 | 0.611 | 0.275 |
| MC2 | recall_at_20_effort | +0.045 | 0.211 | 0.125 |
