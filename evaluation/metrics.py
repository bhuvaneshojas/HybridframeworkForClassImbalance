"""Evaluation metrics for (imbalanced) software defect prediction.

* compute_metrics          threshold metrics + AUC / PR-AUC / Brier for one set of predictions
* metrics_from_predictions the same for fixed 0/1 predictions (e.g. pooled over CV folds,
                           where every fold has its own threshold)
* aggregate_folds          mean and sample std (ddof=1) over folds
* effort_metrics           effort-aware ranking metrics: Recall@20% LOC (PofB20), Popt, IFA,
                           Recall / Precision@20% of modules
* bootstrap_ci             percentile bootstrap confidence intervals (resampling modules)
* corrected_ttest          Nadeau-Bengio corrected resampled t-test (CV folds overlap)
* wilcoxon_comparison      Wilcoxon signed-rank test + paired Cohen's d
* select_threshold         threshold maximising a criterion (on TRAINING predictions only)
"""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "auc", "pr_auc", "mcc",
               "gmean", "balanced_accuracy", "specificity", "npv", "fpr", "fnr", "brier"]
EFFORT_KEYS = ["recall_at_20_effort", "popt", "ifa", "recall_at_20_modules",
               "precision_at_20_modules"]
THRESHOLD_CRITERIA = ["youden", "mcc", "f1", "accuracy", "gmean"]


# ── Threshold selection (always on TRAINING / out-of-fold predictions) ───────

def _confusion_at(probs, y, t):
    pred = probs >= t
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    return tp, fp, fn, tn


def _criterion(tp, fp, fn, tn, crit):
    P, N = tp + fn, tn + fp
    tpr = tp / P if P else 0.0
    tnr = tn / N if N else 0.0
    if crit == "youden":
        return tpr + tnr - 1
    if crit == "gmean":
        return np.sqrt(tpr * tnr)
    if crit == "accuracy":
        return (tp + tn) / (P + N)
    if crit == "f1":
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    if crit == "mcc":
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        return (tp * tn - fp * fn) / den if den else 0.0
    raise ValueError(f"Unknown threshold criterion {crit!r}")


def select_threshold(probs, y, criterion="youden"):
    """Threshold maximising ``criterion`` on (probs, y)."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    cands = np.unique(np.quantile(probs, np.linspace(0, 1, 401)))
    best_t, best_v = 0.5, -np.inf
    for t in cands:
        v = _criterion(*_confusion_at(probs, y, t), criterion)
        if v > best_v + 1e-12:
            best_t, best_v = float(t), v
    return best_t


def youden_threshold(probs, y):
    return select_threshold(probs, y, "youden")


# ── Classification metrics ───────────────────────────────────────────────────

def metrics_from_predictions(y_true, probs, y_pred, threshold=None) -> dict:
    """Metrics for given 0/1 predictions. ``probs`` (P(defective)) feed the ranking
    metrics (AUC, PR-AUC) and the Brier score; pass None to skip them."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    P, N = tp + fn, tn + fp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / P if P else 0.0
    spec = tn / N if N else 0.0
    mcc_den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    m = {
        "accuracy": (tp + tn) / (P + N),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0,
        "mcc": (tp * tn - fp * fn) / mcc_den if mcc_den else 0.0,
        "gmean": float(np.sqrt(rec * spec)),
        "balanced_accuracy": (rec + spec) / 2,
        "specificity": spec,
        "npv": tn / (tn + fn) if (tn + fn) else 0.0,
        "fpr": fp / N if N else 0.0,
        "fnr": fn / P if P else 0.0,
    }
    m = {k: float(v) for k, v in m.items()}
    m.update({"tp": tp, "fp": fp, "fn": fn, "tn": tn})
    if probs is not None:
        probs = np.asarray(probs, dtype=np.float64)
        both = P > 0 and N > 0
        m["auc"] = float(roc_auc_score(y_true, probs)) if both else float("nan")
        m["pr_auc"] = float(average_precision_score(y_true, probs)) if both else float("nan")
        m["brier"] = float(np.mean((probs - y_true) ** 2))
    if threshold is not None:
        m["threshold"] = float(threshold)
    return m


def compute_metrics(y_true, probs, threshold=0.5) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    return metrics_from_predictions(y_true, probs, (probs >= threshold).astype(int), threshold)


# ── Effort-aware metrics ─────────────────────────────────────────────────────

def ranking(scores, effort):
    """Inspection order: highest score first, ties broken by smaller effort."""
    return np.lexsort((np.asarray(effort), -np.asarray(scores, dtype=np.float64)))


def _curve(y, effort, order):
    """Cumulative share of effort (x) and of defective modules found (y) when
    modules are inspected in ``order``; starts at (0, 0)."""
    e, d = effort[order], y[order]
    x = np.concatenate([[0.0], np.cumsum(e) / e.sum()])
    c = np.concatenate([[0.0], np.cumsum(d) / max(d.sum(), 1)])
    return x, c


def _area(x, c):
    return float(np.sum((x[1:] - x[:-1]) * (c[1:] + c[:-1]) / 2))


def _prep_effort(y_true, effort):
    return (np.asarray(y_true).astype(int),
            np.maximum(np.asarray(effort, dtype=np.float64), 1.0))


def effort_curve(y_true, scores, effort):
    """(x, y) of the effort curve, for plotting."""
    y, e = _prep_effort(y_true, effort)
    return _curve(y, e, ranking(scores, e))


def effort_metrics(y_true, scores, effort, budget=0.2) -> dict:
    """Effort-aware metrics of a ranking (Mende & Koschke 2010; Kamei et al. 2013).

    Modules are inspected from the highest ``scores`` down; ``effort`` is the cost
    of inspecting each one (lines of code, at least 1).

    recall_at_20_effort      share of defective modules found after inspecting 20%
                             of all lines (PofB20)
    popt                     normalised area under the effort curve: 1 = optimal
                             order (defective first, smallest first), 0 = worst
    ifa                      clean modules inspected before the first defective one
    recall/precision_at_20_modules  when the top 20% of modules are inspected
    """
    y, e = _prep_effort(y_true, effort)
    if y.sum() == 0 or y.sum() == len(y):
        return {k: float("nan") for k in EFFORT_KEYS}
    order = ranking(scores, e)
    x, c = _curve(y, e, order)
    a_m = _area(x, c)
    a_best = _area(*_curve(y, e, np.lexsort((e, -y))))    # defective first, small first
    a_worst = _area(*_curve(y, e, np.lexsort((-e, y))))   # clean first, large first
    k = max(1, int(np.ceil(budget * len(y))))
    top = y[order[:k]]
    return {
        "recall_at_20_effort": float(np.interp(budget, x, c)),
        "popt": float(1 - (a_best - a_m) / (a_best - a_worst)) if a_best > a_worst else float("nan"),
        "ifa": int(np.argmax(y[order] == 1)),
        "recall_at_20_modules": float(top.sum() / y.sum()),
        "precision_at_20_modules": float(top.mean()),
    }


# ── Confident mode (classification with a reject option) ────────────────────

def select_confident(probs, y, target=0.95, grid=400):
    """Cut-offs (t_lo, t_hi) for a three-way decision: "clean" if p < t_lo,
    "defective" if p >= t_hi, "uncertain" otherwise. Chosen on (probs, y) — use
    TRAINING / out-of-fold predictions only — to decide as many modules as
    possible while accuracy on the decided ones stays >= target.

    Returns (t_lo, t_hi, coverage); (None, None, 0.0) if the target is unreachable.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y).astype(int)
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    n = len(p)
    clean_prefix = np.concatenate([[0], np.cumsum(ys == 0)])     # clean among first i
    def_suffix = np.concatenate([np.cumsum((ys == 1)[::-1])[::-1], [0]])  # defective from i on
    cand = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, grid)), [np.inf]]))
    pos = np.searchsorted(ps, cand, side="left")                 # index of first p >= t
    lo_i = pos[:, None]                                          # clean = p < t_lo
    hi_i = pos[None, :]                                          # defective = p >= t_hi
    valid = cand[:, None] <= cand[None, :]
    decided = lo_i + (n - hi_i)
    correct = clean_prefix[lo_i] + def_suffix[hi_i]
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(decided > 0, correct / np.maximum(decided, 1), 0.0)
    ok = valid & (decided > 0) & (acc >= target)
    if not ok.any():
        return None, None, 0.0
    cov = np.where(ok, decided, -1)
    i, j = np.unravel_index(np.argmax(cov), cov.shape)
    return float(cand[i]), float(cand[j]), float(decided[i, j] / n)


def selective_metrics(y_true, probs, t_lo, t_hi) -> dict:
    """Outcome of the three-way decision on labelled data."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probs, dtype=np.float64)
    if t_lo is None:
        clean = defect = np.zeros(len(y), bool)
    else:
        clean, defect = p < t_lo, p >= t_hi
    dec = clean | defect
    n_def = max(int(y.sum()), 1)
    return {
        "coverage": float(dec.mean()),
        "accuracy_on_decided": float(np.mean(((defect & (y == 1)) | (clean & (y == 0)))[dec]))
        if dec.any() else float("nan"),
        "decided": int(dec.sum()), "n": int(len(y)),
        "correct": int(((defect & (y == 1)) | (clean & (y == 0))).sum()),
        "predicted_clean": int(clean.sum()), "predicted_defective": int(defect.sum()),
        "uncertain": int((~dec).sum()),
        "defects_flagged": float((defect & (y == 1)).sum() / n_def),
        "defects_in_uncertain": float((~dec & (y == 1)).sum() / n_def),
        "defects_missed_as_clean": float((clean & (y == 1)).sum() / n_def),
    }


def selective_cv(probs, y, folds, target=0.95):
    """Leakage-free estimate of confident mode from cross-validation output:
    each fold's cut-offs are chosen on the OTHER folds' out-of-fold predictions."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y).astype(int)
    folds = np.asarray(folds)
    lo = np.full(len(y), np.nan)
    hi = np.full(len(y), np.nan)
    for k in np.unique(folds):
        a, b, _ = select_confident(p[folds != k], y[folds != k], target)
        te = folds == k
        lo[te], hi[te] = (-np.inf, np.inf) if a is None else (a, b)
    clean, defect = p < lo, p >= hi
    dec = clean | defect
    n_def = max(int(y.sum()), 1)
    correct = (defect & (y == 1)) | (clean & (y == 0))
    return {
        "target": target, "coverage": float(dec.mean()),
        "accuracy_on_decided": float(correct[dec].mean()) if dec.any() else float("nan"),
        "decided": int(dec.sum()), "n": int(len(y)), "correct": int(correct.sum()),
        "predicted_clean": int(clean.sum()), "predicted_defective": int(defect.sum()),
        "defects_flagged": float((defect & (y == 1)).sum() / n_def),
        "defects_in_uncertain": float((~dec & (y == 1)).sum() / n_def),
    }


# ── Uncertainty ──────────────────────────────────────────────────────────────

CI_KEYS = ["accuracy", "precision", "recall", "f1", "mcc", "auc", "pr_auc", "brier",
           "balanced_accuracy"]


def bootstrap_ci(y_true, probs, y_pred, effort=None, n_boot=1000, alpha=0.05, seed=0) -> dict:
    """Percentile bootstrap confidence intervals (resampling modules) of the
    metrics of a fixed set of predictions; {metric: [low, high]}."""
    y = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.asarray(y_pred).astype(int)
    eff = None if effort is None else np.asarray(effort, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ekeys = ["recall_at_20_effort", "popt"] if eff is not None else []
    vals = {k: [] for k in CI_KEYS + ekeys}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        m = metrics_from_predictions(y[i], probs[i], y_pred[i])
        for k in CI_KEYS:
            vals[k].append(m[k])
        if ekeys:
            em = effort_metrics(y[i], probs[i], eff[i])
            for k in ekeys:
                vals[k].append(em[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))]
            for k, v in vals.items() if v}


def aggregate_folds(fold_metrics: list, keys=None) -> dict:
    """Mean and sample standard deviation (ddof=1) of each metric over folds."""
    agg = {}
    for k in keys or (METRIC_KEYS + EFFORT_KEYS):
        vals = np.array([m[k] for m in fold_metrics if k in m], dtype=np.float64)
        vals = vals[~np.isnan(vals)]
        if len(vals):
            agg[k] = {"mean": float(vals.mean()),
                      "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    return agg


# ── Statistics ───────────────────────────────────────────────────────────────

def cohens_d_paired(a, b):
    diff = np.asarray(a) - np.asarray(b)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else 0.0


def corrected_ttest(a, b, test_train_ratio):
    """Nadeau & Bengio (2003) corrected resampled t-test for paired CV scores.

    The folds of a cross-validation share training data, so a plain paired test
    over folds is over-confident; the variance is inflated by
    (1/k + n_test/n_train). For k-fold CV, test_train_ratio = 1 / (k - 1).
    """
    from scipy.stats import t as t_dist

    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    d = d[~np.isnan(d)]
    k = len(d)
    out = {"mean_diff": float(d.mean()) if k else float("nan")}
    if k < 2:
        return {**out, "t": float("nan"), "p_value": 1.0, "significant": False}
    var = d.var(ddof=1)
    if var == 0:
        same = d.mean() == 0
        return {**out, "t": float("nan"), "p_value": 1.0 if same else 0.0,
                "significant": not same}
    t = d.mean() / np.sqrt((1 / k + test_train_ratio) * var)
    p = float(2 * t_dist.sf(abs(t), k - 1))
    return {**out, "t": float(t), "p_value": p, "significant": bool(p < 0.05)}


def wilcoxon_comparison(ours, baselines: dict, alpha=0.05) -> dict:
    from scipy.stats import wilcoxon

    out = {}
    for name, other in baselines.items():
        ours_, other_ = np.asarray(ours), np.asarray(other)
        try:
            stat, p = wilcoxon(ours_, other_, zero_method="zsplit")
        except ValueError:
            stat, p = float("nan"), 1.0
        out[name] = {
            "statistic": float(stat), "p_value": float(p),
            "significant": bool(p < alpha),
            "cohens_d": cohens_d_paired(ours_, other_),
            "mean_diff": float(np.mean(ours_ - other_)),
        }
    return out


# ── Pretty printing ──────────────────────────────────────────────────────────

_SHOW = ["accuracy", "precision", "recall", "f1", "auc", "mcc", "fpr"]


def print_fold_summary(dataset, agg, fold_metrics):
    print(f"\n{'=' * 78}\n {dataset} - per-fold results\n{'=' * 78}")
    print("fold  " + "  ".join(f"{k[:8]:>8s}" for k in _SHOW) + "  thresh")
    for i, m in enumerate(fold_metrics):
        print(f"{i + 1:>4d}  " + "  ".join(f"{m[k]:8.4f}" for k in _SHOW)
              + f"  {m['threshold']:.3f}")
    print("-" * 78)
    print("mean  " + "  ".join(f"{agg[k]['mean']:8.4f}" for k in _SHOW))
    print(" std  " + "  ".join(f"{agg[k]['std']:8.4f}" for k in _SHOW))


def print_pooled_summary(pooled: dict, ci: dict = None):
    keys = ["accuracy", "precision", "recall", "f1", "mcc", "auc", "pr_auc", "brier"]
    print(f"\n{'=' * 78}\n Pooled out-of-fold metrics (every module predicted once"
          f"{', 95% bootstrap CI' if ci else ''})\n{'=' * 78}")
    for name, m in pooled.items():
        print(f"{name}")
        for k in keys:
            if k in m:
                c = (ci or {}).get(name, {}).get(k)
                print(f"   {k:<10s} {m[k]:.4f}" + (f"   [{c[0]:.4f}, {c[1]:.4f}]" if c else ""))


def print_effort_summary(effort: dict):
    print(f"\n{'=' * 78}\n Effort-aware ranking (inspect highest risk first; effort = LOC)\n{'=' * 78}")
    print(f"{'Ranking':<28s}{'Recall@20%LOC':>14s}{'Popt':>8s}{'IFA':>6s}"
          f"{'Recall@20%mod':>15s}{'Prec@20%mod':>13s}")
    for name, m in effort.items():
        print(f"{name:<28s}{m['recall_at_20_effort']:>14.3f}{m['popt']:>8.3f}{m['ifa']:>6d}"
              f"{m['recall_at_20_modules']:>15.3f}{m['precision_at_20_modules']:>13.3f}")


def print_wilcoxon_summary(wx):
    print(f"\n{'=' * 78}\n Wilcoxon signed-rank test (paired over folds)\n{'=' * 78}")
    for name, r in wx.items():
        sig = "YES" if r["significant"] else "no"
        print(f"vs {name:<26s} p={r['p_value']:.4g}  significant={sig:<3s}  "
              f"d={r['cohens_d']:+.3f}  mean diff={r['mean_diff']:+.4f}")


def print_comparison_table(results: dict):
    print(f"\n{'=' * 78}\n Model comparison (mean +- std over folds)\n{'=' * 78}")
    print(f"{'Model':<30s}" + "".join(f"{k:>16s}" for k in ["accuracy", "f1", "auc", "mcc"]))
    for name, agg in results.items():
        print(f"{name:<30s}" + "".join(
            f"{agg[k]['mean']:>9.4f}+-{agg[k]['std']:.3f}" for k in ["accuracy", "f1", "auc", "mcc"]))
