#!/usr/bin/env python3
"""run_experiment.py — Main entry point for AFS-GAN + BiLSTM-Transformer + Meta-Learner.

Runs stratified k-fold cross-validation (default 10 folds) of the full pipeline,
an RF+SMOTE baseline on the same folds, and a Wilcoxon signed-rank comparison.

Usage
-----
# Real data
python run_experiment.py --dataset KC1 --data_path data/raw/kc1.arff

# Your own project (CSV from mine_git.py)
python run_experiment.py --dataset MYPROJ --data_path data/myproj_train.csv

# Smoke test (no real .arff needed)
python run_experiment.py --dataset KC1 --synthetic --n_folds 3 --gan_steps 100 --max_epochs 5

# Force GPU / CPU (default: auto)
python run_experiment.py --dataset JM1 --data_path data/raw/jm1.arff --device cuda

# Custom config file / overrides
python run_experiment.py --config configs/default.yaml --dataset CM1 \\
    --data_path data/raw/cm1.arff --d_model 128 --n_heads 8
"""

import os
import sys
import time
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import StratifiedKFold  # noqa: E402

from data.loader import load_dataset, make_synthetic  # noqa: E402
from data.preprocessing import Preprocessor  # noqa: E402
from data.smote import smote  # noqa: E402
from models.meta_learner import build_random_forest  # noqa: E402
from training.pipeline import run_fold, LEARNERS  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    compute_metrics, metrics_from_predictions, aggregate_folds, select_threshold,
    effort_metrics, effort_curve, bootstrap_ci, corrected_ttest, wilcoxon_comparison,
    print_fold_summary, print_pooled_summary, print_effort_summary, print_wilcoxon_summary,
    print_comparison_table, THRESHOLD_CRITERIA,
)
from evaluation.visualize import (  # noqa: E402
    plot_roc, plot_pr, plot_effort_curve, plot_calibration, plot_confusion_matrix,
    plot_training_curves, plot_feature_importance, plot_attention_heatmap,
)
from utils.config import load_yaml, resolve_device, set_seed  # noqa: E402
from utils.logger import ExperimentLogger, get_logger  # noqa: E402

logger = get_logger("afs_gan")
HERE = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE: RF + SMOTE (same outer folds; threshold chosen on training OOF)
# ─────────────────────────────────────────────────────────────────────────────

def run_rf_baseline(X, y, splits, criterion="f1", seed=42, n_trees=300):
    """Per-fold metrics plus out-of-fold probabilities and 0/1 predictions."""
    fold_metrics = []
    oof_p, oof_pred = np.full(len(y), np.nan), np.zeros(len(y), dtype=int)
    for tr_idx, te_idx in splits:
        X_tr, X_te, y_tr, y_te = X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]
        prep = Preprocessor()
        X_tr_n = prep.fit_transform(X_tr)
        X_te_n = prep.transform(X_te)
        oof = np.zeros(len(y_tr))
        for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_tr_n, y_tr):
            Xa, ya = smote(X_tr_n[itr], y_tr[itr], seed=seed)
            oof[iva] = build_random_forest(n_trees, seed).fit(Xa, ya).predict_proba(X_tr_n[iva])[:, 1]
        theta = select_threshold(oof, y_tr, criterion)
        Xa, ya = smote(X_tr_n, y_tr, seed=seed)
        probs = build_random_forest(n_trees, seed).fit(Xa, ya).predict_proba(X_te_n)[:, 1]
        fold_metrics.append(compute_metrics(y_te, probs, theta))
        oof_p[te_idx], oof_pred[te_idx] = probs, (probs >= theta).astype(int)
    return fold_metrics, oof_p, oof_pred


EFFORT_CANDIDATES = ["LOC_TOTAL", "loc", "NUMBER_OF_LINES", "LOC_EXECUTABLE", "lOCode"]


def find_effort(X, names, requested=None):
    """(column name, values) of the lines-of-code column used as inspection effort."""
    low = [n.lower() for n in names]
    for c in ([requested] if requested else EFFORT_CANDIDATES):
        if c and c.lower() in low:
            v = X[:, low.index(c.lower())].astype(np.float64)
            return names[low.index(c.lower())], np.where(np.isnan(v), np.nanmedian(v), v)
    if requested:
        raise SystemExit(f"--effort_column {requested!r} not found")
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(description="AFS-GAN + BiLSTM-Transformer + Meta-Learner for SDP")
    a = p.add_argument
    a("--config", default=os.path.join(HERE, "configs", "default.yaml"))
    # Dataset / experiment
    a("--dataset", default="KC1")
    a("--data_path", default=None, help=".arff or .csv (default: data/raw/<dataset>.arff)")
    a("--label_column", default=None,
      help="label column of the data file (default: defective/bug/label/... or the last column)")
    a("--synthetic", action="store_true", help="Use synthetic data (smoke test)")
    a("--dedup", action="store_true", help="Drop duplicate / conflicting rows")
    a("--out_dir", default="results")
    a("--n_folds", type=int, default=10)
    a("--seed", type=int, default=42)
    a("--device", default="auto")
    a("--threshold_metric", default="accuracy", choices=THRESHOLD_CRITERIA,
      help="criterion for the cut-off, chosen on training predictions (default: accuracy; "
           "f1 / youden catch far more defects)")
    a("--no_baseline", action="store_true")
    a("--effort_column", default=None,
      help="lines-of-code column for effort-aware metrics (default: LOC_TOTAL / loc / ...)")
    a("--bootstrap", type=int, default=1000,
      help="bootstrap resamples for 95%% confidence intervals of pooled metrics (0 = off)")
    a("--verbose", action="store_true")
    # Preprocessing
    a("--iqr_k", type=float, default=1.5)
    a("--no_log", action="store_true")
    # AFS-SHAP
    a("--afs_alpha", type=float, default=0.6)
    a("--afs_trees", type=int, default=100)
    a("--k_min", type=int, default=3)
    a("--k_max", type=int, default=0, help="0 = adaptive greedy K*")
    a("--pac_lambda", type=float, default=0.05)
    # cWGAN-GP
    a("--gan_ratio", type=float, default=0.5, help="n_defective/n_clean after augmentation; 0 disables")
    a("--latent_dim", type=int, default=64)
    a("--gan_hidden", type=int, default=128)
    a("--gp_lambda", type=float, default=10.0)
    a("--lr_g", type=float, default=2e-4)
    a("--lr_d", type=float, default=2e-4)
    a("--n_critic", type=int, default=3)
    a("--gan_steps", type=int, default=500)
    a("--gan_batch", type=int, default=256)
    # BiLSTM-Transformer
    a("--hidden_dim", type=int, default=64)
    a("--d_model", type=int, default=64)
    a("--n_heads", type=int, default=4)
    a("--d_ff", type=int, default=128)
    a("--transformer_layers", type=int, default=2)
    a("--bilstm_layers", type=int, default=1)
    a("--dropout", type=float, default=0.2)
    # Training
    a("--lr", type=float, default=1e-3)
    a("--weight_decay", type=float, default=1e-4)
    a("--max_epochs", type=int, default=100)
    a("--patience", type=int, default=12)
    a("--batch_size", type=int, default=128)
    a("--grad_clip", type=float, default=1.0)
    a("--es_frac", type=float, default=0.15)
    # Trees
    a("--xgb_trees", type=int, default=400)
    a("--xgb_lr", type=float, default=0.03)
    a("--xgb_depth", type=int, default=4)
    a("--rf_trees", type=int, default=300)
    a("--no_class_weight", action="store_true",
      help="do not up-weight defective modules (favours accuracy over catching defects)")
    # Meta-learner
    a("--meta_cv_folds", type=int, default=5)
    a("--meta_C", type=float, default=1.0)
    return p


def parse_args(argv=None, parser=None):
    """Parse CLI flags on top of the YAML config (CLI wins). ``parser`` lets
    train.py reuse this with its extra flags."""
    p = parser or build_parser()
    pre, _ = p.parse_known_args(argv)
    cfg = load_yaml(pre.config)
    known = {act.dest for act in p._actions}
    unknown = set(cfg) - known
    if unknown:
        raise SystemExit(f"Unknown keys in {pre.config}: {sorted(unknown)}")
    p.set_defaults(**cfg)  # YAML < CLI
    args = p.parse_args(argv)
    args.device = resolve_device(args.device)
    if args.data_path is None:
        args.data_path = os.path.join("data", "raw", f"{args.dataset.lower()}.arff")
    return args


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    t0 = time.time()
    logger.info(f"Dataset: {args.dataset} | Device: {args.device} | Folds: {args.n_folds} | "
                f"Seed: {args.seed} | threshold: {args.threshold_metric}")

    if args.synthetic:
        logger.info("Using synthetic data (smoke-test mode)")
        X, y, feat_names = make_synthetic(n=500, d=21, seed=args.seed)
    else:
        X, y, feat_names, _ = load_dataset(args.data_path, args.label_column, dedup=args.dedup)
    logger.info(f"n={len(X)}, d={len(feat_names)}, defect rate={100 * y.mean():.1f}%")

    out_dir = os.path.join(args.out_dir, args.dataset)
    elog = ExperimentLogger(out_dir=out_dir, dataset=args.dataset)
    elog.log_config(vars(args))

    eff_name, effort = find_effort(X, feat_names, args.effort_column)
    logger.info(f"Effort-aware metrics: {'effort = ' + eff_name if eff_name else 'off (no LOC column)'}")

    n, k = len(y), args.n_folds
    splits = list(StratifiedKFold(k, shuffle=True, random_state=args.seed).split(X, y))
    OURS = "AFS-GAN+BiLSTM-T (Ours)"
    oof_p = {OURS: np.full(n, np.nan), **{nm: np.full(n, np.nan) for nm in LEARNERS}}
    oof_pred = {nm: np.zeros(n, dtype=int) for nm in oof_p}
    fold_of = np.zeros(n, dtype=int)
    folds = []
    for fold_idx, (tr, te) in enumerate(splits):
        logger.info(f"  -- Fold {fold_idx + 1}/{k} --")
        r = run_fold(X[tr], y[tr], X[te], y[te], feat_names, args, fold_idx)
        if effort is not None:
            r["metrics"].update(effort_metrics(y[te], r["_final"], effort[te]))
        oof_p[OURS][te] = r["_final"]
        oof_pred[OURS][te] = (r["_final"] >= r["metrics"]["threshold"]).astype(int)
        for i, nm in enumerate(LEARNERS):
            oof_p[nm][te] = r["_P_test"][:, i]
            oof_pred[nm][te] = (r["_P_test"][:, i] >= r["_base_t"][i]).astype(int)
        fold_of[te] = fold_idx + 1
        folds.append(r)
        elog.log_fold(fold_idx, {kk: v for kk, v in r.items() if not kk.startswith("_")})
        if fold_idx == 0:
            _plots(r, args, out_dir)

    fold_metrics = [r["metrics"] for r in folds]
    agg = aggregate_folds(fold_metrics)
    print_fold_summary(args.dataset, agg, fold_metrics)

    comparison = {OURS: agg}
    for name in LEARNERS:
        comparison[f"  {name} only"] = aggregate_folds([r["base_learners"][name] for r in folds])
    by_crit = {c: aggregate_folds([r["by_criterion"][c] for r in folds]) for c in THRESHOLD_CRITERIA}

    elog.log_summary("ours", agg)
    elog.log_summary("ablation_base_learners", {kk.strip(): v for kk, v in comparison.items()})
    elog.log_summary("ours_by_threshold_criterion", by_crit)
    elog.log_summary("mean_k_star", float(np.mean([r["k_star"] for r in folds])))
    elog.log_summary("mean_meta_weights", {
        nm: float(np.mean([r["meta_weights"][nm] for r in folds])) for nm in LEARNERS})

    rf_folds = None
    if not args.no_baseline:
        logger.info("Running RF+SMOTE baseline on the same folds...")
        rf_folds, rf_p, rf_pred = run_rf_baseline(X, y, splits, args.threshold_metric,
                                                  args.seed, args.rf_trees)
        if effort is not None:
            for (_, te), f in zip(splits, rf_folds):
                f.update(effort_metrics(y[te], rf_p[te], effort[te]))
        oof_p["RF+SMOTE"], oof_pred["RF+SMOTE"] = rf_p, rf_pred
        rf_agg = aggregate_folds(rf_folds)
        comparison["RF+SMOTE (baseline)"] = rf_agg
        tested = ["f1", "mcc", "auc", "accuracy"] + (["popt", "recall_at_20_effort"]
                                                       if effort is not None else [])
        ours_v = {m: np.array([f[m] for f in fold_metrics]) for m in tested}
        rf_v = {m: np.array([f[m] for f in rf_folds]) for m in tested}
        wx = {m: wilcoxon_comparison(ours_v[m], {"RF+SMOTE": rf_v[m]}) for m in tested}
        ct = {m: corrected_ttest(ours_v[m], rf_v[m], 1.0 / (k - 1)) for m in tested}
        elog.log_summary("baseline_rf_smote", rf_agg)
        elog.log_summary("wilcoxon_vs_rf_smote", wx)
        elog.log_summary("corrected_ttest_vs_rf_smote", ct)

    # Pooled out-of-fold evaluation: every module is predicted exactly once, by
    # the model that did not see it; F1/precision/MCC from the summed confusion
    # matrix (Forman & Scholz 2010), with bootstrap CIs.
    pooled = {nm: metrics_from_predictions(y, oof_p[nm], oof_pred[nm]) for nm in oof_p}
    ci = {}
    if args.bootstrap > 0:
        for nm in [OURS] + (["RF+SMOTE"] if "RF+SMOTE" in oof_p else []):
            ci[nm] = bootstrap_ci(y, oof_p[nm], oof_pred[nm], effort, n_boot=args.bootstrap,
                                  seed=args.seed)
    elog.log_summary("pooled", pooled)
    elog.log_summary("always_clean_accuracy", float(1 - y.mean()))
    elog.log_summary("pooled_ci95", ci)

    eff_summary = None
    if effort is not None:
        rankings = {OURS: oof_p[OURS], f"{OURS[:-7]} risk/LOC": oof_p[OURS] / np.maximum(effort, 1)}
        if "RF+SMOTE" in oof_p:
            rankings["RF+SMOTE"] = oof_p["RF+SMOTE"]
        rankings["Largest modules first"] = effort
        rankings["Smallest modules first"] = -effort
        eff_summary = {nm: effort_metrics(y, s, effort) for nm, s in rankings.items()}
        elog.log_summary("effort_column", eff_name)
        elog.log_summary("effort_aware_pooled", eff_summary)
        _pooled_plots(args.dataset, out_dir, y, oof_p, oof_pred[OURS], effort, rankings)
    else:
        _pooled_plots(args.dataset, out_dir, y, oof_p, oof_pred[OURS], None, None)
    _write_oof(os.path.join(out_dir, "oof_predictions.csv"), y, fold_of, oof_p, oof_pred, effort)

    print_comparison_table(comparison)
    print_pooled_summary({nm: pooled[nm] for nm in ([OURS, "RF+SMOTE"] if "RF+SMOTE" in pooled
                                                     else [OURS])}, ci)
    if eff_summary:
        print_effort_summary(eff_summary)
    if rf_folds is not None:
        print(f"\n{'=' * 78}\n Ours vs RF+SMOTE over folds: Wilcoxon / Nadeau-Bengio corrected "
              f"t-test\n{'=' * 78}")
        for m in tested:
            w, c = wx[m]["RF+SMOTE"], ct[m]
            print(f"   {m:<20s} mean diff {c['mean_diff']:+.4f}   Wilcoxon p={w['p_value']:.3g}   "
                  f"corrected t p={c['p_value']:.3g}   {'significant' if c['significant'] else 'n.s.'}")
    print(f"\n Accuracy in context: always predicting 'clean' scores {1 - y.mean():.4f}; this model "
          f"(pooled, {args.threshold_metric} cut-off) {pooled[OURS]['accuracy']:.4f} while catching "
          f"{100 * pooled[OURS]['recall']:.0f}% of defective modules")
    print(f"\n Accuracy / MCC by threshold criterion (all chosen on training data):")
    for c in THRESHOLD_CRITERIA:
        a_ = by_crit[c]
        print(f"   {c:<9s} acc={a_['accuracy']['mean']:.4f}  f1={a_['f1']['mean']:.4f}  "
              f"mcc={a_['mcc']['mean']:.4f}  recall={a_['recall']['mean']:.4f}")

    elog.log_summary("runtime_sec", time.time() - t0)
    summary = elog.save()
    logger.info(f"Saved {os.path.join(out_dir, 'results.json')} and oof_predictions.csv "
                f"({time.time() - t0:.0f}s)")
    return summary


def _write_oof(path, y, fold_of, oof_p, oof_pred, effort):
    import csv

    names = list(oof_p)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "fold", "actual"] + [f"p[{nm}]" for nm in names]
                   + [f"pred[{nm}]" for nm in names] + (["effort"] if effort is not None else []))
        for i in range(len(y)):
            w.writerow([i, fold_of[i], int(y[i])] + [f"{oof_p[nm][i]:.5f}" for nm in names]
                       + [int(oof_pred[nm][i]) for nm in names]
                       + ([f"{effort[i]:g}"] if effort is not None else []))


def _pooled_plots(dataset, out_dir, y, oof_p, ours_pred, effort, rankings):
    try:
        names = list(oof_p)
        plot_roc(y, oof_p[names[0]], dataset, out_dir, extra={nm: oof_p[nm] for nm in names[1:]},
                 fname="roc_pooled.png", title="ROC (pooled out-of-fold)")
        plot_pr(y, oof_p, dataset, out_dir)
        plot_calibration(y, oof_p[names[0]], dataset, out_dir)
        plot_confusion_matrix(y, ours_pred, dataset, out_dir, fname="confusion_matrix_pooled.png")
        if rankings:
            curves = {nm: effort_curve(y, s, effort) for nm, s in rankings.items()}
            curves["Optimal"] = effort_curve(y, y - 1e-9 * effort, effort)
            plot_effort_curve(curves, dataset, out_dir)
    except Exception as e:  # plotting must never kill an experiment
        logger.warning(f"  pooled plotting failed: {e}")


def _plots(r, args, out_dir):
    try:
        y_te, final, P = r["_y_test"], r["_final"], r["_P_test"]
        sel = r["_selector"]
        plot_roc(y_te, final, args.dataset, out_dir,
                 extra={n: P[:, i] for i, n in enumerate(LEARNERS)})
        plot_confusion_matrix(y_te, (final >= r["metrics"]["threshold"]).astype(int),
                              args.dataset, out_dir)
        plot_feature_importance(sel.rho_, sel.mi_scores_, sel.shap_scores_, r["_names"],
                                sel.selected_indices_, out_dir=out_dir, dataset=args.dataset)
        tr = r["_trainer"]
        if tr is not None:
            plot_training_curves(tr.history["train_loss"], tr.history["val_auc"],
                                 args.dataset, out_dir, early_stop=getattr(tr, "best_epoch", None))
            A = tr.attention(r["_X_te"][:, :, None])
            plot_attention_heatmap(A, list(sel.selected_names_), args.dataset, out_dir)
    except Exception as e:  # plotting must never kill an experiment
        logger.warning(f"  plotting failed: {e}")


if __name__ == "__main__":
    main()
