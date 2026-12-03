#!/usr/bin/env python3
"""tune_accuracy.py — leakage-free hyperparameter tuning for ACCURACY.

Nested protocol (the test fold never influences any choice):

  outer 10-fold CV (same folds as run_experiment.py)
    for every candidate configuration:
      fit the full pipeline on the outer TRAINING part only; its inner
      cross-fitting already yields cross-validated predictions of every training
      module (model.meta_oof_) -> inner accuracy at the accuracy-optimal cut-off
    select the candidate with the best inner accuracy (ties -> the simpler, earlier one)
    score ONLY the selected model on the outer test fold

The reported numbers are those of the selected models. For transparency the
outer-test accuracy of every candidate is stored too, marked as not used for
selection (picking the best of those would be test-set tuning).

Usage
-----
python tune_accuracy.py --dataset KC1
python tune_accuracy.py --dataset KC1 --save_model     # + final tuned model on all data
python tune_accuracy.py --dataset KC1 --candidates default no_gan_unweighted
"""

import os
import sys
import json
import time
import argparse
import warnings
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import StratifiedKFold  # noqa: E402

import run_experiment  # noqa: E402
from data.loader import load_dataset, make_synthetic  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    bootstrap_ci, compute_metrics, corrected_ttest, metrics_from_predictions,
)
from models.predictor import HybridDefectPredictor  # noqa: E402
from utils.config import set_seed  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger("afs_gan")

# Candidates, simplest first. All use the accuracy-optimal cut-off. Up-weighting
# defective modules and GAN oversampling help to FIND defects but push
# probabilities towards "defective", so accuracy-oriented variants switch them off.
CANDIDATES = {
    "default": {},
    "no_gan": {"gan_ratio": 0.0},
    "no_gan_unweighted": {"gan_ratio": 0.0, "no_class_weight": True},
    "unweighted_all_features": {"gan_ratio": 0.0, "no_class_weight": True, "k_min": 999, "k_max": 999},
    "unweighted_big_trees": {"gan_ratio": 0.0, "no_class_weight": True, "xgb_trees": 800,
                             "xgb_depth": 6, "xgb_lr": 0.02, "rf_trees": 500},
    "unweighted_wide_net": {"gan_ratio": 0.0, "no_class_weight": True, "d_model": 128,
                            "hidden_dim": 128, "d_ff": 256},
    "unweighted_big_trees_all_features": {"gan_ratio": 0.0, "no_class_weight": True,
                                          "k_min": 999, "k_max": 999, "xgb_trees": 800,
                                          "xgb_depth": 6, "xgb_lr": 0.02, "rf_trees": 500},
    "unweighted_big_trees_strong_meta": {"gan_ratio": 0.0, "no_class_weight": True,
                                         "xgb_trees": 800, "xgb_depth": 6, "xgb_lr": 0.02,
                                         "rf_trees": 500, "meta_C": 0.1},
    "unweighted_long_training": {"gan_ratio": 0.0, "no_class_weight": True, "lr": 5e-4,
                                 "max_epochs": 200, "patience": 25},
}


def parse_args(argv=None):
    p = run_experiment.build_parser()
    p.description = "Leakage-free tuning of the pipeline for accuracy"
    p.add_argument("--candidates", nargs="+", default=list(CANDIDATES), choices=list(CANDIDATES))
    p.add_argument("--save_model", action="store_true",
                   help="also select a configuration on ALL data and save it as "
                        "saved_models/<dataset>.tuned.afsgan.zip")
    p.add_argument("--tune_dir", default="results_tuned")
    args = run_experiment.parse_args(argv, parser=p)
    args.threshold_metric = "accuracy"
    return args


def candidate_args(base, overrides):
    a = SimpleNamespace(**vars(base))
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def inner_accuracy(model):
    """Accuracy of the model's cross-validated training predictions at its
    accuracy-optimal cut-off (training data only)."""
    t = model.thresholds_["accuracy"]
    return float(np.mean((model.meta_oof_ >= t) == model.calib_y_))


def select(X, y, names, base, candidates, seed):
    """Fit every candidate on (X, y); return (best name, best model, inner scores)."""
    scores, best = {}, (None, None, -np.inf)
    for name in candidates:
        m = HybridDefectPredictor(candidate_args(base, CANDIDATES[name])).fit(X, y, names, seed=seed)
        scores[name] = inner_accuracy(m)
        logger.info(f"     {name:<26s} inner accuracy {scores[name]:.4f}")
        if scores[name] > best[2] + 1e-9:
            best = (name, m, scores[name])
    return best[0], best[1], scores


def main(argv=None):
    a = parse_args(argv)
    set_seed(a.seed)
    t0 = time.time()
    if a.synthetic:
        X, y, names = make_synthetic(n=500, d=21, seed=a.seed)
        label_name, source = "defective", "synthetic"
    else:
        X, y, names, label_name = load_dataset(a.data_path, a.label_column, dedup=a.dedup)
        source = a.data_path
    logger.info(f"Tuning {a.dataset} for accuracy: n={len(y)}, candidates={a.candidates}")
    out_dir = os.path.join(a.tune_dir, a.dataset)
    os.makedirs(out_dir, exist_ok=True)

    k = a.n_folds
    splits = list(StratifiedKFold(k, shuffle=True, random_state=a.seed).split(X, y))
    oof_p, oof_pred = np.full(len(y), np.nan), np.zeros(len(y), dtype=int)
    folds = []
    for fi, (tr, te) in enumerate(splits):
        logger.info(f"  -- Fold {fi + 1}/{k} --")
        seed = a.seed + 1000 * fi
        name, model, scores = select(X[tr], y[tr], names, a, a.candidates, seed)
        p = model.predict_proba(X[te])
        t = model.thresholds_["accuracy"]
        m = compute_metrics(y[te], p, t)
        oof_p[te], oof_pred[te] = p, (p >= t).astype(int)
        folds.append({"fold": fi + 1, "selected": name, "inner_accuracy": scores,
                      "metrics": m})
        logger.info(f"  Fold {fi + 1}: selected {name} -> test accuracy {m['accuracy']:.4f} "
                    f"(recall {m['recall']:.3f})")

    pooled = metrics_from_predictions(y, oof_p, oof_pred)
    ci = bootstrap_ci(y, oof_p, oof_pred, n_boot=a.bootstrap, seed=a.seed) if a.bootstrap else {}
    accs = np.array([f["metrics"]["accuracy"] for f in folds])
    counts = {c: sum(f["selected"] == c for f in folds) for c in a.candidates}

    # comparison with the untuned pipeline in accuracy mode (same folds, from run_experiment)
    ref = None
    rj = os.path.join(a.out_dir, a.dataset, "results.json")
    if os.path.exists(rj):
        with open(rj, encoding="utf-8") as fh:
            r = json.load(fh)
        ref_acc = [f["by_criterion"]["accuracy"]["accuracy"] for f in r["folds"]]
        if len(ref_acc) == k:
            ref = {"untuned_accuracy_mean": float(np.mean(ref_acc)),
                   "tuned_minus_untuned": corrected_ttest(accs, ref_acc, 1.0 / (k - 1))}

    res = {
        "dataset": a.dataset, "n_modules": int(len(y)), "always_clean_accuracy": float(1 - y.mean()),
        "candidates": {c: CANDIDATES[c] for c in a.candidates},
        "selection_counts": counts,
        "fold_mean": {"accuracy": float(accs.mean()), "accuracy_std": float(accs.std(ddof=1)),
                      "recall": float(np.mean([f["metrics"]["recall"] for f in folds]))},
        "pooled": pooled, "pooled_ci95": ci, "folds": folds,
        "vs_untuned": ref, "runtime_sec": time.time() - t0,
        "note": "outer-test metrics come from the configuration selected on training data only",
    }

    final = None
    if a.save_model:
        logger.info("Selecting the final configuration on all data...")
        name, model, scores = select(X, y, names, a, a.candidates, a.seed)
        path = os.path.join("saved_models", f"{a.dataset.lower()}.tuned.afsgan.zip")
        os.makedirs("saved_models", exist_ok=True)
        cv = {"source": os.path.join(out_dir, "tuning.json"), "threshold_metric": "accuracy",
              **{kk: round(pooled[kk], 4) for kk in
                 ["accuracy", "precision", "recall", "f1", "auc", "mcc", "fpr", "fnr"]}}
        model.save(path, extra={"dataset": a.dataset, "data_source": source,
                                "label_name": label_name, "cv_estimate": cv,
                                "tuned_config": name})
        final = {"selected": name, "inner_accuracy": scores, "path": path}
        res["final_model"] = final

    with open(os.path.join(out_dir, "tuning.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)

    c = ci.get("accuracy")
    print(f"\n{'=' * 78}\n {a.dataset} — accuracy-tuned (nested, leakage-free)\n{'=' * 78}")
    print(f" always 'clean'      : {1 - y.mean():.4f}")
    print(f" tuned, pooled       : {pooled['accuracy']:.4f}" + (f"  95% CI [{c[0]:.4f}, {c[1]:.4f}]" if c else "")
          + f"   defects caught {100 * pooled['recall']:.0f}%")
    print(f" tuned, fold mean    : {accs.mean():.4f} +- {accs.std(ddof=1):.4f}")
    if ref:
        tt = ref["tuned_minus_untuned"]
        print(f" untuned (acc mode)  : {ref['untuned_accuracy_mean']:.4f}   difference "
              f"{tt['mean_diff']:+.4f}, corrected t-test p={tt['p_value']:.3g}")
    print(f" selected configs    : {counts}")
    if final:
        print(f" final model         : {final['path']} ({final['selected']})")
    print(f" saved               : {os.path.join(out_dir, 'tuning.json')}  ({time.time() - t0:.0f}s)")
    return res


if __name__ == "__main__":
    main()
