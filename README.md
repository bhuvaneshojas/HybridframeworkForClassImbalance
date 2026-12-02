# AFS-GAN + BiLSTM-Transformer + Meta-Learner for Software Defect Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1%2B-orange)](https://pytorch.org/)
[![License MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Official implementation of the paper:

> **AFS-GAN + BiLSTM-Transformer: A Novel Adaptive Feature Selection and
> Generative Adversarial Network-Augmented Bidirectional LSTM-Transformer
> Framework for Software Defect Prediction**
>
> Bhuvaneshwaran A, Deisy C — Thiagarajar College of Engineering, 2025

---

## Architecture

```
Raw input X (n modules x d static code metrics)
    │
    ▼
Phase 1 — Preprocessing (fit on training fold only)
    Median imputation → signed log1p → IQR clipping → Z-score → drop constant cols
    │
    ▼
Phase 2a — AFS-SHAP Feature Selection
    rho_j = alpha * MI~(X_j; Y) + (1 - alpha) * |SHAP|~_j      (exact TreeSHAP)
    K* = argmax_k  AUC_cv(top-k) - lambda * sqrt((k ln d + ln 1/delta) / 2n)   (PAC penalty)
    │
Phase 2b — DC-GAN Augmentation  (conditional WGAN-GP, inner-train data only)
    Class-balanced training of G(z, y), D(x, y) → synthesise defective modules to 1:2
    │
    ▼
Phase 3 — BiLSTM-Transformer Dual Encoder
    Feature tokens: each selected metric (in AFS rank order) is one time step
    BiLSTM  → H (local / sequential view)
    Transformer encoder → Z (global / pairwise view)
    Cross-attention: Z queries H → LayerNorm(Z + C) → mean pool → z_final
    Head: MLP([z_final ; x]) → P(defect)
    │
    ▼
Phase 4 — Stacked Ensemble Meta-Learner
    Base learners: BiLSTM-T, XGBoost, Random Forest
    Out-of-fold probabilities via inner cross-fitting (no leakage)
    Logistic-regression meta-model on base-learner log-odds  (+ PAC-Bayes bound)
    Decision threshold chosen on cross-validated TRAINING predictions
    │
    ▼
P(defect | x) → binary label
```

### Evaluation protocol (leakage-free)

For each of the 10 outer stratified folds, **everything is fitted on the training
part only**: preprocessing statistics, AFS-SHAP scores and K\*, the GAN, all base
learners, the meta-learner and the decision threshold. Inside each outer fold,
5-fold inner cross-fitting produces genuine out-of-fold predictions for the
meta-learner; the GAN is re-trained inside every inner fold and the BiLSTM-T
early-stops on a separate split, so no synthetic sample or stopping decision has
seen the rows it is scored on. The outer test fold is used once, for scoring.

### Metrics (`evaluation/metrics.py`)

| Group | Metrics | How |
|---|---|---|
| Threshold | accuracy, precision, recall, F1, MCC, G-mean, balanced accuracy, specificity, NPV, FPR, FNR | at the cut-off chosen on training predictions |
| Ranking / probability | ROC-AUC, PR-AUC, Brier score, calibration plot | threshold-free |
| Effort-aware | Recall@20% LOC (PofB20), Popt, IFA, Recall / Precision@20% of modules | inspect the highest-risk modules first; effort = lines of code |
| Uncertainty | 95% percentile bootstrap CI (1,000 resamples of modules) | pooled out-of-fold predictions |
| Significance | Nadeau–Bengio corrected resampled t-test, Wilcoxon signed-rank, paired Cohen's d | ours vs RF+SMOTE over folds |

**How the numbers are aggregated**

- **Primary numbers are pooled out-of-fold.** Every module is predicted exactly
  once, by a model that never saw it. F1, precision and MCC come from the summed
  confusion matrix, which is unbiased with few defects per fold (Forman & Scholz, 2010).
- **Per fold:** the mean ± sample standard deviation over folds is reported too.
- **Significance test:** the corrected t-test is the main one. CV folds share
  training data, so plain tests over folds are over-confident.
- **Effort-aware baselines:** effort-aware results are always compared with
  "largest modules first" and "smallest modules first". A size-only ranking is
  a strong baseline in defect prediction (Zhou et al., 2018), and a model is only
  useful if it beats it.

---

## Results (NASA MDP, 10-fold stratified CV, seed 42)

**Accuracy mode and accuracy tuning (current default)**

`results/` holds the accuracy-mode run and `results_tuned/` the nested tuning
(`tune_accuracy.py`: 9 setups, chosen per fold on training data only).

| Dataset | Always "clean" | Accuracy mode | Tuned (95% CI) | Tuned − untuned (corrected t-test p) | Defects caught (tuned) |
|---|---:|---:|---|---|---:|
| CM1 | 0.905 | 0.895 | 0.897 (0.87–0.92) | +0.002 (p = 0.51) | 4% |
| JM1 | 0.807 | 0.816 | 0.818 (0.81–0.83) | +0.001 (p = 0.48) | 15% |
| KC1 | 0.846 | 0.858 | 0.864 (0.85–0.88) | +0.006 (p = 0.31) | 30% |
| PC1 | 0.931 | 0.938 | 0.938 (0.92–0.95) | +0.000 (p = 1.00) | 25% |
| MC2 | 0.677 | 0.714 | 0.733 (0.66–0.80) | +0.019 (p = 0.36) | 39% |
| **All 14,758 modules** | **0.824** | **0.833** | **0.835** | | |

- **Tuning gain:** tuning adds 0.2 points overall, and no gain is statistically
  significant. No setup won consistently; the per-fold winners vary.
- **Against "always clean":** accuracy-mode accuracy is barely above it, and on
  CM1 it is below it.
- **Practical meaning:** these numbers mark the practical limit of these
  metrics, not a shortfall of tuning.
- **Tuned models:** saved as `saved_models/<dataset>.tuned.afsgan.zip`.

**F1 mode (finds defects)**

Produced by `bash run_all_datasets.sh --threshold_metric f1` and stored in
`results_f1_mode/`. Its `summary.md` has every table: pooled metrics, fold
mean ± std, base learners, effort-aware results and significance tests.

**Pooled out-of-fold metrics with 95% bootstrap confidence intervals**

| Dataset | Modules | Defective | Accuracy | Precision | Recall | F1 | MCC | AUC-ROC |
|---------|--------:|----------:|---------:|----------:|-------:|---:|----:|--------:|
| CM1 | 505 | 9.5 % | 0.818 (0.78–0.85) | 0.266 (0.18–0.36) | 0.521 (0.36–0.66) | 0.352 (0.24–0.45) | 0.279 (0.16–0.38) | 0.790 (0.72–0.85) |
| JM1 | 10,878 | 19.3 % | 0.746 (0.74–0.75) | 0.394 (0.38–0.41) | 0.588 (0.57–0.61) | 0.472 (0.46–0.49) | 0.324 (0.31–0.34) | 0.759 (0.75–0.77) |
| KC1 | 2,107 | 15.4 % | 0.803 (0.79–0.82) | 0.405 (0.36–0.45) | 0.588 (0.53–0.64) | 0.479 (0.44–0.52) | 0.373 (0.32–0.42) | 0.818 (0.79–0.84) |
| PC1 | 1,107 | 6.9 % | 0.908 (0.89–0.92) | 0.370 (0.28–0.46) | 0.487 (0.37–0.59) | 0.420 (0.33–0.51) | 0.376 (0.28–0.47) | 0.884 (0.84–0.92) |
| MC2 | 161 | 32.3 % | 0.634 (0.56–0.71) | 0.459 (0.35–0.56) | 0.750 (0.63–0.87) | 0.569 (0.47–0.66) | 0.307 (0.17–0.45) | 0.706 (0.61–0.79) |

The fold means are almost the same (average over datasets: accuracy 0.782,
F1 0.455, AUC 0.796, MCC 0.338). The small datasets' wide intervals, such as
CM1's MCC from 0.16 to 0.38, show how uncertain any single number from them is.

**Comparison on the same folds (pooled MCC)**

| Dataset | Ours (stacked) | BiLSTM-T only | XGBoost only | RF only | RF+SMOTE |
|---------|---------------:|--------------:|-------------:|--------:|---------:|
| CM1 | 0.279 | 0.265 | 0.296 | 0.185 | 0.195 |
| JM1 | 0.324 | 0.268 | 0.292 | 0.305 | 0.319 |
| KC1 | 0.373 | 0.321 | 0.340 | 0.354 | 0.390 |
| PC1 | 0.376 | 0.268 | 0.377 | 0.407 | 0.435 |
| MC2 | 0.307 | 0.155 | 0.367 | 0.269 | 0.186 |

**Effort-aware ranking (Popt; 1 = optimal order, 0.5 ≈ random; effort = LOC)**

| Dataset | Ours, by probability | Ours, by risk per line | RF+SMOTE | Largest first | Smallest first |
|---------|---------------------:|-----------------------:|---------:|--------------:|---------------:|
| CM1 | 0.546 | **0.658** | 0.552 | 0.410 | 0.590 |
| JM1 | 0.427 | **0.697** | 0.470 | 0.336 | 0.668 |
| KC1 | 0.485 | **0.685** | 0.550 | 0.367 | 0.633 |
| PC1 | 0.726 | **0.796** | 0.756 | 0.420 | 0.579 |
| MC2 | 0.468 | 0.765 | 0.407 | 0.233 | **0.767** |

**What the results show**

- **Against its own parts:** the stacked model beats its BiLSTM-T component on
  every dataset.
- **Against RF+SMOTE (Nadeau–Bengio corrected t-test over folds):**
  - the only significant difference in accuracy, F1, MCC or AUC is higher
    accuracy on CM1 (p = 0.026);
  - MC2's accuracy gain is significant under a plain Wilcoxon test (p = 0.043)
    but not under the corrected test (p = 0.20), which accounts for CV folds
    sharing training data;
  - on effort-aware ranking RF+SMOTE is significantly *better* on JM1 and KC1
    (Popt p < 0.02).
- **Use risk per line to rank for review:** sorting by raw probability puts
  large functions first. On a lines-reviewed budget that loses to the trivial
  "smallest first" order on 4 of 5 datasets. Sorting by probability ÷ LOC
  beats both size baselines on CM1, JM1, KC1 and PC1, and ties on MC2.
- **GAN ablation:** an ablation of the deep learner (5-fold CV on PC1/CM1/MC2)
  found GAN augmentation does not raise its AUC (mean 0.771 without GAN, 0.764
  at 1:2, 0.754 at 1:1). That is why the default ratio is 1:2 rather than full
  balance.

> The NASA MDP datasets are noisy and imbalanced (7–32 % defective). Accuracy
> alone is misleading: always predicting "clean" scores 0.81–0.93 accuracy here.
> Report MCC, AUC, PR-AUC and F1 alongside it.
>
> `--threshold_metric` trades precision against recall: `youden` for higher
> recall, `accuracy` for higher accuracy. Every run logs the metrics under all
> five criteria in `results.json` (`ours_by_threshold_criterion`).

---

## Setup

```bash
git clone https://github.com/bhuvanesh0312/afs-gan-bilstm-transformer.git
cd afs-gan-bilstm-transformer
pip install -r requirements.txt
```

### Datasets

```bash
python download_datasets.py          # CM1, JM1, KC1, PC1, MC2 → data/raw/*.arff
```

This fetches the NASA MDP `.arff` files from the
[NASADefectDataset](https://github.com/klainfo/NASADefectDataset) mirror. Any
PROMISE-style `.arff`/`.csv` file whose last column is the defect label also works.

---

## Run

```bash
# Single dataset (device auto-detected: CUDA if available)
python run_experiment.py --dataset KC1 --data_path data/raw/kc1.arff

# Force a device
python run_experiment.py --dataset JM1 --data_path data/raw/jm1.arff --device cuda

# Smoke test (no real data needed, ~1 min)
python run_experiment.py --dataset SYN --synthetic --n_folds 3 --gan_steps 100 --max_epochs 5

# All 5 datasets + summary table (results/summary.md)
bash run_all_datasets.sh
bash run_all_datasets.sh --device cuda --threshold_metric youden   # flags pass through

# Ablations
python run_experiment.py --dataset KC1 --gan_ratio 0      # no GAN augmentation
python run_experiment.py --dataset KC1 --k_max 40 --k_min 40  # no feature selection
python run_experiment.py --dataset KC1 --dedup            # remove duplicate/conflicting rows
```

All hyperparameters live in [configs/default.yaml](configs/default.yaml); any
command-line flag overrides the YAML value (`--config my.yaml` to use another file).

### Outputs (`results/<DATASET>/`)

| File | Content |
|------|---------|
| `results.json` | config, per-fold metrics, K\*, selected features, meta weights, PAC bounds, fold summary, pooled metrics + 95% CIs, effort-aware results, ablation, RF+SMOTE baseline, corrected t-test + Wilcoxon |
| `oof_predictions.csv` | every module's out-of-fold probability and prediction from each model, its fold and its LOC |
| `roc_pooled.png`, `pr_curve.png` | pooled ROC / precision-recall curves: stacked model, base learners, RF+SMOTE |
| `effort_curve.png` | defects found vs lines inspected: model, RF+SMOTE, size baselines, optimal |
| `calibration.png` | predicted probability vs observed defect rate |
| `confusion_matrix_pooled.png` | pooled confusion matrix |
| `roc.png` | ROC of the stacked model and each base learner (fold 1) |
| `confusion_matrix.png` | Confusion matrix (fold 1) |
| `feature_importance.png` | AFS-SHAP ranking, selected features highlighted |
| `training_curves.png` | BiLSTM-T train loss / validation AUC |
| `attention_heatmap.png` | Mean cross-attention map between feature tokens |

---

## Use it on real code (end product)

`run_experiment.py` *measures* how well the method works. The end product
*flags defect-prone functions* in your code. Everything runs locally.

### Quick start

```bash
pip install -r requirements.txt
python check_setup.py          # checks Python, packages, GPU, git, data, models
python app.py                  # web interface at http://127.0.0.1:8765
```

The app has three tabs:

- **Predict**: pick a model, then upload a metrics CSV/ARFF or type a source
  folder path. You get every function ranked by risk. Move the cut-off and the
  expected catch rate and precision update live. You can download the results as CSV.
- **Train**: label your project's git history, then train a model on it or on
  any labelled CSV/ARFF.
- **Models**: what each saved model was trained on and how well it is expected
  to do. You can also download a blank input template.

Ready-trained models for the five NASA datasets are written to `saved_models/`
by `python train.py --dataset <KC1|JM1|CM1|PC1|MC2>`.

### The recommended workflow: train on your own history

A model only works well on code like the code it was trained on. The best
setup is your own project's history:

```bash
# 1. Label: measure every function at past releases; a function is "defective"
#    if a later bug-fix commit changed it (SZZ-style labelling)
python mine_git.py --repo ../myproject --releases v1.0,v1.1 --until v1.2 --out data/myproject_train.csv
#    (no tags? --window_days 180 snapshots the code as it was 180 days ago)

# 2. Measure expected performance (optional, ~10x longer), then train
python run_experiment.py --dataset MYPROJECT --data_path data/myproject_train.csv --no_baseline
python train.py          --dataset MYPROJECT --data_path data/myproject_train.csv

# 3. Predict the current code: a source folder works directly
python predict.py --model saved_models/myproject.afsgan.zip --input ../myproject/src --top 20
```

**What `mine_git.py` does**
- A commit counts as a bug fix when its message matches "fix", "bug", "defect",
  "crash", "regression", and similar words (`--fix_pattern`).
- It does not count when its subject is about typos, docs or formatting
  (`--exclude_pattern`).
- Commits that touch more than 30 functions are ignored as sweeping
  refactors (`--max_functions_per_fix`).
- Vendored, generated and test code is skipped. Use `--exclude 'path/*'` to skip more.
- **History metrics** are added for each function: `HIST_CHANGES`, `HIST_CHURN`,
  `HIST_AUTHORS`, `HIST_PAST_FIXES` and `HIST_FILE_AGE_DAYS`. They come from the
  365 days *before* each snapshot (`--history_days`; 0 turns them off), so they
  never see the fixes used as labels. Change history is a stronger defect
  signal than code size (Moser et al. 2008; Rahman & Devanbu 2013).
- **Measured on `psf/requests`** (same data, code metrics only vs code + history):
  - **Cross-validation:** AUC rose from 0.744 to 0.852 and MCC from 0.07 to 0.34,
    with non-overlapping 95% CIs. Accuracy-mode accuracy moved from below
    "always clean" (83.8% vs 84.3%) to above it (86.0%).
  - **The unseen next release (v2.32):** history did not help (AUC 0.70 vs 0.76,
    overlapping CIs; only 10 defective functions).
  - **Why the two disagree:** CV that mixes releases can overstate history's
    value, because the same function appears in several releases. Test release
    by release before relying on it.
- **History at prediction time:** when such a model scores a source folder that
  is a git repository, `predict.py` and the app compute the history metrics
  automatically. Use `extract_metrics.py --history_days 365` for a CSV.

**Real-world check on `psf/requests`**
- Training data: snapshots v2.0, v2.10, v2.20 and v2.26, labelled with fixes up to
  v2.32.0. That gives 848 functions, 15.7% of them defective.
- Training-data 10-fold CV: AUC 0.747 (RF+SMOTE 0.758, not significantly different).
- Test: the model then predicted v2.32.0, which it had never seen, using the
  fixes made after that release as ground truth.
- Result: AUC 0.763 (95% CI 0.57–0.91). At the default cut-off it caught 8 of
  the 10 functions that later needed a fix, while flagging 42% of functions.
- Only 4.3% of v2.32.0 functions later needed a fix, so most flags are false
  alarms (precision 0.08).
- **The trivial baseline did better.** Reviewing the 20% *largest* functions
  found 9 of the 10. The model's top 20% found 5.
- With only 10 defects every interval is wide, so this one release cannot
  settle which is better. It does show why each evaluation should include the
  size baselines.

### Evaluating a trained model: `evaluate.py`

Score a labelled test set the model never saw, such as the next release
labelled by `mine_git.py`, and get a full report:

```bash
python mine_git.py --repo ../myproject --releases v1.2 --until HEAD --out data/myproject_v1.2.csv
python evaluate.py --model saved_models/myproject.afsgan.zip --input data/myproject_v1.2.csv
```

`reports/<input>/report.md` (plus `report.json`, `predictions.csv` and plots) contains:
- every metric above, with 95% bootstrap CIs;
- the confusion matrix;
- what cross-validation promised versus what happened, for each cut-off rule and recall target;
- effort-aware results against the size baselines;
- each base learner's AUC;
- the gap to the model's cross-validated estimate.

### Measuring code yourself: `extract_metrics.py`

```bash
python extract_metrics.py ../myproject/src --out data/myproject_now.csv
python extract_metrics.py ../myproject --rev v1.2 --out data/v1.2.csv    # a past revision, no checkout
```

This writes one row per function with the 40 NASA MDP metric columns (`LOC_TOTAL`,
`CYCLOMATIC_COMPLEXITY`, `HALSTEAD_VOLUME`, ...), named exactly as in the datasets.

- **Languages:** C, C++, Java, C#, JavaScript, TypeScript, Go and Python.
- **Checked against the NASA data:** the Halstead, density, comment-percentage and
  condition-count formulas reproduce the published columns for more than 98% of
  NASA modules.
- **Approximations:** NODE/EDGE_COUNT and the essential, design and global-data
  complexities are documented approximations ([codemetrics/common.py](codemetrics/common.py)),
  because the internals of NASA's McCabe IQ tool are not public.

This is why the NASA-trained models are a starting point, not the best choice
for your code: your numbers come from a different tool on different software.
Train on your own history for real use.

### Choosing the cut-off

By default (**accuracy mode**), a module is flagged at the threshold that
maximises accuracy on cross-validated training predictions.

> **Accuracy mode finds few defects.** It reaches its accuracy by flagging very
> few modules, so it misses about 80% of defective ones (see *Accuracy in
> context* below). `train.py`, `predict.py` and the app print a warning when it
> is in use. **To find defects, pick one of the other options:**

| Option | Meaning |
|--------|---------|
| *(default)* | accuracy-optimal threshold (highest accuracy, few defects caught) |
| `--threshold_metric f1` | F1-optimal threshold: about 50–75% of defects caught, lower accuracy |
| `--target_recall 0.8` | catch about 80% of defective modules (more false alarms) |
| `--flag_top 20` | flag the riskiest 20% of the input (fixed review budget) |
| `--threshold_metric youden` | the threshold chosen for another criterion (youden, mcc, f1, accuracy, gmean) |
| `--threshold 0.4` | a fixed probability |

### Confident mode: about 95% accuracy on what it answers

```bash
python predict.py --model saved_models/kc1.afsgan.zip --input modules.csv --confident 0.95
```

The model answers only when it is sure: **clean** below a low cut-off and
**defective** above a high one. Everything in between is marked **uncertain**
for human review.
- **Where the cut-offs come from:** they are chosen on the model's
  cross-validated training predictions, so that about 95% of the answers are right.
- **What gets reported:** accuracy on the answered modules, always together with
  the share answered.
- **Where to find it:** the app (*Confident only*), `evaluate.py` and
  `results/summary.md` (table 0b) all report it.
- **NASA result (leakage-free):** with a 95% target it answered 38% of all
  14,758 modules with 94.8% accuracy (PC1: 97% answered; KC1: 59%; JM1: 26%).
  Most defective modules end up "uncertain", so the confident answers are
  mainly a list of modules that are safe to skip.

Each model stores the thresholds for every criterion, so `predict.py`
switches modes without retraining. To make F1 the default for new models, set
`threshold_metric: f1` in [configs/default.yaml](configs/default.yaml).

For every cut-off, `predict.py` (and the app) prints what to expect: the share of
defective modules caught, how many flags are real, and the false-alarm rate.
These are measured on the model's cross-validated training predictions, which
are stored in the bundle.

### Input and output files

- **Input:** a `.csv` or `.arff` with one row per module and the metric columns
  the model was trained on (matched by name, any order, extras ignored).
  `predict.py --model M --template blank.csv` writes the header you need.
  `--allow_missing` fills absent columns with the training median.
  A `module` column is used as the module name. A label column, if present,
  makes `predict.py` also print accuracy, recall and so on.
- **Output:** `<input>_predictions.csv`, sorted by risk:

| module | defect_probability | prediction | risk_rank |
|--------|-------------------:|------------|----------:|
| src/requests/models.py::PreparedRequest.prepare_body | 0.6548 | defective | 1 |
| src/requests/cookies.py::RequestsCookieJar.list_paths | 0.0294 | clean | 200 |

From Python:

```python
from models.predictor import HybridDefectPredictor
model = HybridDefectPredictor.load("saved_models/kc1.afsgan.zip")
probs = model.predict_proba(X)               # X: (n, d) in model.feature_names_in_ order
t = model.threshold_for(recall=0.8)          # cut-off for ~80% recall
print(model.operating_point(t))              # expected recall / precision / false alarms
```

### Model files are safe to load

A bundle (`*.afsgan.zip`) contains:
- JSON settings;
- NumPy arrays, read with `allow_pickle=False` (network weights, preprocessing
  statistics, and the random forest's trees as plain arrays);
- XGBoost's own JSON model.

There is no pickle, so opening a model file cannot run code. Every member is
SHA-256 checked, so a corrupted or edited file is refused. Old `*.pt` pickle
bundles are no longer loaded; retrain them with `train.py`. Predictions from
the new format were verified identical to the old one (difference under 1e-14).

### Limits

- **Expected performance:** accuracy is about 0.75–0.90 depending on the dataset.
  On very imbalanced data the default cut-off misses 40–50% of defective
  modules. Use `--target_recall` to catch more, at the cost of more false alarms.
- **What it reads:** static metrics only. It sees how complex a function is, not
  what the code means. Use it to decide where to review and test first, not as
  a verdict.
- **Labelling accuracy:** git labelling depends on commit messages. A bug fixed
  without a "fix"-like message is missed, and so is a function renamed before
  its fix.

---

## Project Structure

```
├── configs/
│   └── default.yaml          # All hyperparameters
├── data/
│   ├── loader.py             # PROMISE .arff/.csv loader (+ dedup) + synthetic data
│   ├── preprocessing.py      # Phase 1: impute, log, clip, normalise
│   ├── afs_shap.py           # Phase 2a: AFS-SHAP feature selection
│   ├── dcgan.py              # Phase 2b: conditional WGAN-GP augmentation
│   ├── smote.py              # SMOTE for the RF+SMOTE baseline
│   └── sequencer.py          # Tabular → feature-token sequence
├── models/
│   ├── bilstm_transformer.py # Phase 3: BiLSTM + Transformer + cross-attention
│   ├── deep_head.py          # Full deep classifier
│   ├── meta_learner.py       # Phase 4: XGBoost + RF + LogReg stacking, PAC-Bayes bound
│   ├── predictor.py          # Whole pipeline as one fit / save / load / predict object
│   └── bundle.py             # Safe model files (zip of JSON + arrays, no pickle)
├── training/
│   ├── trainer.py            # Training loop, early stopping on val AUC
│   └── pipeline.py           # One outer fold: nested cross-fitting of all phases
├── evaluation/
│   ├── metrics.py            # Threshold, ranking, effort-aware metrics; bootstrap CIs; corrected t-test
│   └── visualize.py          # ROC, PR, effort curve, calibration, CM, curves, importance, attention
├── utils/
│   ├── config.py             # YAML loader, device / seed helpers
│   └── logger.py             # Console + JSON experiment logger
├── codemetrics/
│   ├── common.py             # NASA metric columns + derived-metric formulas
│   ├── clike.py              # C / C++ / Java / C# / JS / TS / Go analyser
│   ├── pyfile.py             # Python analyser (ast + tokenize)
│   ├── git.py                # Measure past revisions; map bug fixes to functions
│   └── history.py            # Process metrics: changes, churn, authors, past fixes, file age
├── webapp/
│   └── index.html            # The app's single-page interface
├── tests/
│   ├── test_smoke.py         # Pipeline components + train/save/load/predict
│   └── test_end_product.py   # Extractor, git labelling, safe bundles, cut-offs, app API
├── run_experiment.py         # Evaluation: 10-fold CV of the method
├── train.py                  # End product: train + save the final model
├── predict.py                # End product: score modules (CSV/ARFF or a source folder)
├── evaluate.py               # Full evaluation report of a trained model on a labelled test set
├── tune_accuracy.py          # Nested, leakage-free tuning of the pipeline for accuracy
├── extract_metrics.py        # End product: source code -> NASA metrics CSV
├── mine_git.py               # End product: git history -> labelled training CSV
├── app.py                    # End product: local web interface
├── check_setup.py            # Verify installation, GPU, data and models
├── run_all_datasets.sh       # All 5 datasets + summary
├── summarize_results.py      # results/*/results.json → summary.md / .csv
├── download_datasets.py      # Fetch NASA MDP .arff files
└── requirements.txt
```

---

## Key Hyperparameters

| Component | Parameter | Value |
|-----------|-----------|-------|
| AFS-SHAP | alpha (MI weight) | 0.6 |
| AFS-SHAP | PAC penalty weight lambda | 0.05 |
| DC-GAN | GP penalty lambda | 10.0 |
| DC-GAN | Latent dim | 64 |
| DC-GAN | Generator steps / n_critic | 500 / 3 |
| DC-GAN | Minority : majority after augmentation | 1 : 2 (`--gan_ratio 0.5`) |
| BiLSTM | Hidden units H | 64 (x2 bidirectional) |
| Transformer | d_model / heads / layers / d_ff | 64 / 4 / 2 / 128 |
| Training | Optimiser, learning rate | AdamW, 1e-3 (decay on plateau) |
| Training | Max epochs | 100 (early stop on val AUC, patience 12) |
| Trees | XGBoost / RF trees | 400 / 300 |
| Ensemble | Inner cross-fitting folds | 5 |
| Ensemble | Threshold criterion | accuracy (on training OOF predictions; `f1` to find more defects) |

The encoder is deliberately compact: the datasets have 160–10,900 modules and
≤ 40 features, and larger encoders (d_model 512, 4 layers) only overfit. Use
`--d_model 512 --n_heads 8 --transformer_layers 4 --hidden_dim 256 --d_ff 2048`
to reproduce the large configuration.

---

## Tests

```bash
python -m pytest tests -v     # 25 tests, ~30 s on CPU
```

---

## Citation

```bibtex
@article{bhuvaneshwaran2025afsgan,
  title     = {AFS-GAN + BiLSTM-Transformer: A Novel Framework for Software Defect Prediction},
  author    = {Bhuvaneshwaran, A and Deisy, C},
  journal   = {Information and Software Technology},
  year      = {2025},
  publisher = {Elsevier}
}
```

---

## Contact

- Bhuvaneshwaran A — bhuvanesh0312@gmail.com (Thiagarajar College of Engineering)
- Deisy C — cdcse@tce.edu (Thiagarajar College of Engineering)
