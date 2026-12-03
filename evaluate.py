#!/usr/bin/env python3
"""evaluate.py — full evaluation report of a trained model on a labelled test set.

Use it for the honest test: a model trained on older data (e.g. past releases)
scored on data it has never seen (e.g. the next release, labelled by
mine_git.py with the fixes made after it).

Reports, with 95% bootstrap confidence intervals:
  * threshold metrics at the chosen cut-off: accuracy, precision, recall, F1, MCC,
    G-mean, balanced accuracy, specificity, NPV, FPR, FNR + confusion matrix
  * ranking / probability quality: ROC-AUC, PR-AUC, Brier score, calibration
  * effort-aware metrics (effort = lines of code): Recall@20% LOC, Popt, IFA,
    Recall/Precision@20% of modules — against "largest first" and "smallest
    first" baselines, which a useful model should beat
  * every operating point: the model's criteria thresholds and recall targets,
    with what cross-validation promised vs what happened on this data
  * each base learner's AUC, and the gap to the model's cross-validated estimate

Usage
-----
python evaluate.py --model saved_models/myproject.afsgan.zip --input data/myproject_next.csv
python evaluate.py --model saved_models/kc1.afsgan.zip --input data/raw/kc1.arff --out_dir reports/kc1_self
"""

import os
import sys
import csv
import json
import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import load_for_prediction, read_table  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    THRESHOLD_CRITERIA, bootstrap_ci, compute_metrics, effort_curve, effort_metrics,
)
from evaluation.visualize import (  # noqa: E402
    plot_calibration, plot_confusion_matrix, plot_effort_curve, plot_pr, plot_roc,
)
from models.predictor import HybridDefectPredictor, LEARNERS  # noqa: E402
from predict import resolve_threshold, score  # noqa: E402
from utils.config import resolve_device  # noqa: E402

EFFORT_CANDIDATES = ["LOC_TOTAL", "loc", "NUMBER_OF_LINES", "LOC_EXECUTABLE", "lOCode"]
MAIN_KEYS = ["accuracy", "precision", "recall", "f1", "mcc", "auc", "pr_auc", "brier",
             "balanced_accuracy"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained model on a labelled test set")
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True, help="labelled .csv / .arff (not used in training!)")
    p.add_argument("--label_column", default=None, help="default: the model's training label name")
    p.add_argument("--id_column", default=None, help="default: 'module' if present")
    p.add_argument("--effort_column", default=None, help="lines-of-code column (default: LOC_TOTAL, ...)")
    p.add_argument("--out_dir", default=None, help="default: reports/<input name>")
    p.add_argument("--bootstrap", type=int, default=1000, help="resamples for 95%% CIs (0 = off)")
    p.add_argument("--allow_missing", action="store_true")
    cut = p.add_mutually_exclusive_group()
    cut.add_argument("--threshold", type=float, default=None)
    cut.add_argument("--threshold_metric", default=None, choices=THRESHOLD_CRITERIA)
    cut.add_argument("--target_recall", type=float, default=None)
    cut.add_argument("--flag_top", type=float, default=None)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def _column(path, name):
    """Values of one column (case-insensitive) using the same rows as the loader."""
    names, rows = read_table(path)
    names = [n.strip() for n in names]
    low = [n.lower() for n in names]
    if name.lower() not in low:
        return None
    j = low.index(name.lower())
    out = []
    for r in rows:
        if len(r) != len(names):
            continue
        try:
            out.append(float(r[j].strip().strip("'\"")))
        except ValueError:
            out.append(np.nan)
    return np.array(out)


def find_effort(path, requested=None):
    for c in ([requested] if requested else EFFORT_CANDIDATES):
        v = _column(path, c) if c else None
        if v is not None:
            return c, np.where(np.isnan(v), np.nanmedian(v), v)
    if requested:
        raise SystemExit(f"--effort_column {requested!r} not found in {path}")
    return None, None


def evaluate(model, X, y, effort=None, threshold=None, threshold_metric=None,
             target_recall=None, flag_top=None, n_boot=1000, seed=0):
    """All evaluation numbers as one dict (see module docstring)."""
    P, probs, rank = score(model, X)
    t, t_src = resolve_threshold(model, probs, threshold, threshold_metric, target_recall, flag_top)
    pred = (probs >= t).astype(int)
    main = compute_metrics(y, probs, t)
    rep = {
        "n_modules": int(len(y)), "n_defective": int(y.sum()),
        "defect_rate": float(y.mean()),
        "always_clean_accuracy": float(1 - y.mean()),
        "cutoff": {"threshold": t, "rule": t_src},
        "metrics": main,
        "ci95": bootstrap_ci(y, probs, pred, effort, n_boot=n_boot, seed=seed) if n_boot else {},
        "base_learners": {nm: {"auc": compute_metrics(y, P[:, i], 0.5)["auc"],
                               "pr_auc": compute_metrics(y, P[:, i], 0.5)["pr_auc"]}
                          for i, nm in enumerate(LEARNERS)},
    }
    # operating points: what cross-validation promised vs what happened here
    ops = []
    pts = [(f"{c}-optimal", model.thresholds_[c]) for c in THRESHOLD_CRITERIA]
    pts += [(f"target recall {int(r * 100)}%", model.threshold_for(r)) for r in (0.5, 0.6, 0.7, 0.8, 0.9)]
    for name, th in pts:
        exp = model.operating_point(th)
        got = compute_metrics(y, probs, th)
        ops.append({"rule": name, "threshold": float(th),
                    "expected_recall": exp["recall"], "recall": got["recall"],
                    "expected_precision": exp["precision"], "precision": got["precision"],
                    "flagged_share": float((probs >= th).mean()), "f1": got["f1"],
                    "mcc": got["mcc"], "accuracy": got["accuracy"]})
    rep["operating_points"] = ops
    # confident mode: answer only when sure (cut-offs from cross-validated training data)
    from evaluation.metrics import selective_metrics

    conf = {}
    for target in (0.90, 0.95):
        lo, hi, cov = model.confident_cutoffs(target)
        if lo is not None:
            conf[f"{int(target * 100)}%"] = {"t_lo": lo, "t_hi": hi, "expected_coverage": cov,
                                             **selective_metrics(y, probs, lo, hi)}
    rep["confident_mode"] = conf
    if effort is not None:
        rankings = {"Model (probability)": probs,
                    "Model (risk per line)": probs / np.maximum(effort, 1),
                    "Largest modules first": effort,
                    "Smallest modules first": -effort}
        rep["effort_aware"] = {nm: effort_metrics(y, s, effort) for nm, s in rankings.items()}
        rep["_rankings"] = rankings
    cv = model.info_.get("cv_estimate")
    if cv:
        rep["cv_estimate"] = cv
        rep["gap_vs_cv"] = {k: main[k] - cv[k] for k in ("accuracy", "precision", "recall",
                                                         "f1", "auc", "mcc") if k in cv}
    rep["_probs"], rep["_pred"], rep["_rank"], rep["_P"] = probs, pred, rank, P
    return rep


def _fmt_ci(rep, k):
    c = rep["ci95"].get(k)
    return f"[{c[0]:.3f}, {c[1]:.3f}]" if c else ""


def write_report(rep, out_dir, title, model_path, input_path, effort_name):
    m = rep["metrics"]
    L = [f"# Evaluation — {title}", "",
         f"- Model: `{model_path}`",
         f"- Test data: `{input_path}`: {rep['n_modules']} modules, {rep['n_defective']} defective "
         f"({100 * rep['defect_rate']:.1f}%)",
         f"- Cut-off: {rep['cutoff']['threshold']:.3f} ({rep['cutoff']['rule']})", "",
         "## Metrics at the cut-off (95% bootstrap CI)", "",
         "| Metric | Value | 95% CI |", "|---|---:|---|"]
    for k in MAIN_KEYS:
        L.append(f"| {k} | {m[k]:.3f} | {_fmt_ci(rep, k)} |")
    for k in ["gmean", "specificity", "npv", "fpr", "fnr"]:
        L.append(f"| {k} | {m[k]:.3f} | |")
    L += ["", f"Confusion matrix: TP {m['tp']}, FP {m['fp']}, FN {m['fn']}, TN {m['tn']}", "",
          f"Accuracy in context: always predicting 'clean' would score "
          f"{rep['always_clean_accuracy']:.3f}; the model scores {m['accuracy']:.3f} "
          f"({m['accuracy'] - rep['always_clean_accuracy']:+.3f}) while catching "
          f"{100 * m['recall']:.0f}% of defective modules.", ""]
    if "gap_vs_cv" in rep:
        L += ["## Compared with the model's cross-validated estimate", "",
              "| Metric | CV estimate | This data | Difference |", "|---|---:|---:|---:|"]
        for k, d in rep["gap_vs_cv"].items():
            L.append(f"| {k} | {rep['cv_estimate'][k]:.3f} | {m[k]:.3f} | {d:+.3f} |")
        L.append("")
    L += ["## Operating points", "",
          "| Rule | Cut-off | Flagged | Recall (expected → actual) | Precision (expected → actual) | F1 | MCC |",
          "|---|---:|---:|---|---|---:|---:|"]
    for o in rep["operating_points"]:
        L.append(f"| {o['rule']} | {o['threshold']:.3f} | {100 * o['flagged_share']:.0f}% | "
                 f"{o['expected_recall']:.2f} → {o['recall']:.2f} | "
                 f"{o['expected_precision']:.2f} → {o['precision']:.2f} | {o['f1']:.3f} | {o['mcc']:.3f} |")
    if rep.get("confident_mode"):
        L += ["", "## Confident mode (answers only when sure; the rest is 'uncertain')", "",
              "| Target | Answered (expected → actual) | Accuracy on answered | Defects among 'uncertain' |",
              "|---|---|---:|---:|"]
        for tg, c in rep["confident_mode"].items():
            L.append(f"| {tg} | {100 * c['expected_coverage']:.0f}% → {100 * c['coverage']:.0f}% | "
                     f"{c['accuracy_on_decided']:.3f} | {100 * c['defects_in_uncertain']:.0f}% |")
    if "effort_aware" in rep:
        L += ["", f"## Effort-aware ranking (effort = `{effort_name}`)", "",
              "| Ranking | Recall@20% LOC | Popt | IFA | Recall@20% modules | Precision@20% modules |",
              "|---|---:|---:|---:|---:|---:|"]
        for nm, e in rep["effort_aware"].items():
            L.append(f"| {nm} | {e['recall_at_20_effort']:.3f} | {e['popt']:.3f} | {e['ifa']} | "
                     f"{e['recall_at_20_modules']:.3f} | {e['precision_at_20_modules']:.3f} |")
        if rep["ci95"].get("popt"):
            L.append(f"\nModel (probability) Popt 95% CI {_fmt_ci(rep, 'popt')}, "
                     f"Recall@20% LOC 95% CI {_fmt_ci(rep, 'recall_at_20_effort')}.")
    L += ["", "## Base learners", "", "| Learner | ROC-AUC | PR-AUC |", "|---|---:|---:|"]
    for nm, b in rep["base_learners"].items():
        L.append(f"| {nm} | {b['auc']:.3f} | {b['pr_auc']:.3f} |")
    L += ["", "Plots: `roc.png`, `pr_curve.png`, `calibration.png`, `confusion_matrix.png`"
          + (", `effort_curve.png`" if "effort_aware" in rep else "") + "."]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in rep.items() if not k.startswith("_")}, fh, indent=2,
                  default=float)


def main(argv=None):
    a = parse_args(argv)
    for what, path in (("model", a.model), ("test data", a.input)):
        if not os.path.isfile(path):
            raise SystemExit(f"{what} file not found: {path}")
    model = HybridDefectPredictor.load(a.model, device=resolve_device(a.device))
    names = [c.strip() for c in read_table(a.input)[0]]
    cols = [c.lower() for c in names]
    label = a.label_column or model.info_.get("label_name")
    if not a.label_column and (not label or label.lower() not in cols):
        # the test file may name its label differently (e.g. 'label' vs 'Defective')
        from data.loader import _LABEL_GUESSES

        guess = next((g for g in _LABEL_GUESSES if g in cols), None)
        if guess is None and a.input.lower().endswith(".arff"):
            guess = cols[-1]  # PROMISE convention: last attribute is the class
        label = names[cols.index(guess)] if guess else label
    id_col = a.id_column or ("module" if "module" in cols else None)
    X, y, ids, missing = load_for_prediction(a.input, model.feature_names_in_, label_name=label,
                                             id_column=id_col, allow_missing=a.allow_missing)
    if y is None:
        raise SystemExit(f"{a.input} has no label column {label!r} (use --label_column)")
    if len(np.unique(y)) < 2:
        raise SystemExit("The test data must contain both defective and clean modules.")
    eff_name, effort = find_effort(a.input, a.effort_column)

    rep = evaluate(model, X, y, effort, a.threshold, a.threshold_metric, a.target_recall,
                   a.flag_top, a.bootstrap)
    title = os.path.splitext(os.path.basename(a.input))[0]
    out_dir = a.out_dir or os.path.join("reports", title)
    os.makedirs(out_dir, exist_ok=True)

    probs, pred, P = rep["_probs"], rep["_pred"], rep["_P"]
    plot_roc(y, probs, title, out_dir, extra={nm: P[:, i] for i, nm in enumerate(LEARNERS)})
    plot_pr(y, {"Model": probs, **{nm: P[:, i] for i, nm in enumerate(LEARNERS)}}, title, out_dir)
    plot_calibration(y, probs, title, out_dir)
    plot_confusion_matrix(y, pred, title, out_dir)
    if effort is not None:
        curves = {nm: effort_curve(y, s, effort) for nm, s in rep["_rankings"].items()}
        curves["Optimal"] = effort_curve(y, y - 1e-9 * effort, effort)
        plot_effort_curve(curves, title, out_dir)
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["module", "defect_probability", "prediction", "risk_rank", "actual"])
        for i in np.argsort(rep["_rank"]):
            w.writerow([ids[i], f"{probs[i]:.4f}", "defective" if pred[i] else "clean",
                        rep["_rank"][i], "defective" if y[i] else "clean"])
    write_report(rep, out_dir, title, a.model, a.input, eff_name)

    m = rep["metrics"]
    print(f"\nTest set: {rep['n_modules']} modules, {rep['n_defective']} defective "
          f"({100 * rep['defect_rate']:.1f}%); cut-off {rep['cutoff']['threshold']:.3f} "
          f"({rep['cutoff']['rule']})")
    for k in MAIN_KEYS:
        print(f"   {k:<18s} {m[k]:.3f}  {_fmt_ci(rep, k)}")
    print(f"   always-clean accuracy {rep['always_clean_accuracy']:.3f} "
          f"(model {m['accuracy'] - rep['always_clean_accuracy']:+.3f}); defects caught "
          f"{100 * m['recall']:.0f}%")
    if "gap_vs_cv" in rep:
        print("   vs CV estimate:  " + ", ".join(f"{k} {d:+.3f}" for k, d in rep["gap_vs_cv"].items()))
    for tg, c in rep.get("confident_mode", {}).items():
        print(f"   confident mode {tg}: answered {100 * c['coverage']:.0f}% of modules with accuracy "
              f"{c['accuracy_on_decided']:.3f}; {100 * c['defects_in_uncertain']:.0f}% of defects "
              f"are in 'uncertain'")
    if "effort_aware" in rep:
        print(f"Effort-aware (effort = {eff_name}):")
        for nm, e in rep["effort_aware"].items():
            print(f"   {nm:<24s} Recall@20%LOC {e['recall_at_20_effort']:.3f}   Popt {e['popt']:.3f}   "
                  f"IFA {e['ifa']}")
    print(f"Report: {os.path.join(out_dir, 'report.md')} (+ report.json, predictions.csv, plots)")
    return rep


if __name__ == "__main__":
    main()
