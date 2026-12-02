#!/usr/bin/env python3
"""predict.py — score software modules with a trained model from train.py.

Input : an .arff or .csv file with one row per module and the same metric columns
        the model was trained on (matched by name, any order; a label column is
        optional — if present, accuracy etc. are printed too). extract_metrics.py
        writes such a file straight from source code.
Output: a CSV with each module's defect probability, predicted label and risk rank.

Choosing the cut-off (pick one; default = the model's F1-optimal threshold):
  --threshold 0.4            a fixed probability
  --threshold_metric youden  the threshold the model chose for another criterion
  --target_recall 0.8        catch ~80% of defective modules (more false alarms)
  --flag_top 20              flag the riskiest 20% of the input (fixed review budget)

Usage
-----
python predict.py --model saved_models/kc1.afsgan.zip --input new_modules.csv
python predict.py --model saved_models/kc1.afsgan.zip --input new_modules.csv \\
    --id_column module --target_recall 0.8 --top 20
python predict.py --model saved_models/kc1.afsgan.zip --template blank.csv
"""

import os
import sys
import csv
import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.loader import load_for_prediction  # noqa: E402
from models.predictor import HybridDefectPredictor  # noqa: E402
from evaluation.metrics import compute_metrics, THRESHOLD_CRITERIA  # noqa: E402
from utils.config import resolve_device  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger("afs_gan")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Predict defect-prone modules with a trained model")
    p.add_argument("--model", required=True, help="bundle written by train.py (*.afsgan.zip)")
    p.add_argument("--input", default=None, help=".arff or .csv of modules to score")
    p.add_argument("--output", default=None, help="default: <input>_predictions.csv")
    p.add_argument("--template", default=None, metavar="CSV",
                   help="write an empty input CSV with the columns this model needs, then exit")
    p.add_argument("--id_column", default=None,
                   help="column naming each module (default: 'module' if present, else row number)")
    p.add_argument("--label_column", default=None,
                   help="true-label column in the input, if any (default: the training label name)")
    cut = p.add_mutually_exclusive_group()
    cut.add_argument("--threshold", type=float, default=None,
                     help="probability cut-off for 'defective' (default: the model's own)")
    cut.add_argument("--threshold_metric", default=None, choices=THRESHOLD_CRITERIA,
                     help="use the threshold the model chose for another criterion")
    cut.add_argument("--target_recall", type=float, default=None, metavar="R",
                     help="cut-off expected to catch this share of defective modules (0-1)")
    cut.add_argument("--flag_top", type=float, default=None, metavar="PCT",
                     help="flag the riskiest PCT%% of the input modules")
    cut.add_argument("--confident", type=float, default=None, metavar="ACC",
                     help="confident mode: answer only when about ACC (e.g. 0.95) of answers "
                          "are expected to be right; the rest are marked 'uncertain'")
    p.add_argument("--allow_missing", action="store_true",
                   help="fill metric columns missing from the input with the training median")
    p.add_argument("--details", action="store_true", help="also write each base learner's probability")
    p.add_argument("--top", type=int, default=10, help="print the N riskiest modules")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    if a.input is None and a.template is None:
        p.error("--input is required (or use --template to get a blank input file)")
    if a.target_recall is not None and not 0 < a.target_recall <= 1:
        p.error("--target_recall must be in (0, 1], e.g. 0.8")
    if a.flag_top is not None and not 0 < a.flag_top <= 100:
        p.error("--flag_top must be a percentage in (0, 100]")
    if a.confident is not None and not 0.5 < a.confident < 1:
        p.error("--confident must be an accuracy between 0.5 and 1, e.g. 0.95")
    return a


# ── reusable pieces (also used by app.py) ────────────────────────────────────

def resolve_threshold(model, probs=None, threshold=None, threshold_metric=None,
                      target_recall=None, flag_top=None):
    """(cut-off, human-readable description) for the chosen cut-off rule."""
    if threshold is not None:
        return float(threshold), "given"
    if threshold_metric:
        return float(model.thresholds_[threshold_metric]), f"{threshold_metric}-optimal"
    if target_recall is not None:
        return model.threshold_for(target_recall), f"targets {100 * target_recall:.0f}% recall"
    if flag_top is not None:
        if probs is None or not len(probs):
            raise ValueError("flag_top needs the probabilities")
        k = max(1, int(np.ceil(len(probs) * flag_top / 100)))
        return float(np.sort(probs)[::-1][k - 1]), f"riskiest {flag_top:g}% of the input"
    return float(model.threshold_), f"{model.threshold_metric_}-optimal, model default"


def score(model, X):
    """Base-learner probabilities, final probabilities and 1-based risk ranks."""
    P = model.base_probas(X)
    probs = model.ensemble_.predict_proba(P)
    order = np.argsort(-probs, kind="stable")
    rank = np.empty(len(probs), dtype=int)
    rank[order] = np.arange(1, len(probs) + 1)
    return P, probs, rank


def write_template(model, path):
    used = set(model.selector_.selected_names_)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["module"] + list(model.feature_names_in_))
    print(f"Wrote {path}: one row per module, columns 'module' + {len(model.feature_names_in_)} "
          f"metrics.")
    print(f"The model relies most on ({len(used)}): {', '.join(model.selector_.selected_names_)}")
    print("All metric columns are needed (use --allow_missing to fill gaps with the training "
          "median).")


def describe_operating_point(model, t):
    op = model.operating_point(t)
    return (f"on cross-validated training data this cut-off caught {100 * op['recall']:.0f}% "
            f"of defective modules; {100 * op['precision']:.0f}% of flagged modules were "
            f"really defective; {100 * op['false_alarm_rate']:.0f}% of clean modules were "
            f"flagged (false alarms)")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main(argv=None):
    a = parse_args(argv)
    model = HybridDefectPredictor.load(a.model, device=resolve_device(a.device))
    info = model.info_
    if a.template:
        write_template(model, a.template)
        if a.input is None:
            return None

    from codemetrics import language_of

    if os.path.isdir(a.input) or language_of(a.input):
        # source code given: measure it first (extract_metrics.py)
        from codemetrics import extract_paths, write_csv
        from extract_metrics import loc_convention

        rows = extract_paths([a.input], loc_convention(a.model))
        if not rows:
            raise SystemExit(f"No functions found in {a.input}")
        from codemetrics.history import HISTORY_COLUMNS, history_for_folder, needs_history

        extra = []
        if needs_history(model.feature_names_in_):
            try:
                history_for_folder(a.input, rows)
                extra = HISTORY_COLUMNS
                print("Added history metrics (last 365 days of git history)")
            except Exception as e:
                print(f"Note: this model uses git history metrics but {a.input} is not in a "
                      f"git repository ({e}); they will be missing")
        base = os.path.basename(os.path.normpath(os.path.abspath(a.input)))
        metrics_csv = os.path.splitext(base)[0] + "_metrics.csv"
        write_csv(rows, metrics_csv, extra_columns=extra)
        print(f"Measured {len(rows)} functions in {a.input} -> {metrics_csv}")
        if a.output is None:
            a.output = os.path.splitext(base)[0] + "_predictions.csv"
        a.input = metrics_csv

    id_column = a.id_column
    if id_column is None:
        from data.loader import read_table

        if "module" in [n.strip().lower() for n in read_table(a.input)[0]]:
            id_column = "module"
    X, y, ids, missing = load_for_prediction(
        a.input, model.feature_names_in_, label_name=a.label_column or info.get("label_name"),
        id_column=id_column, allow_missing=a.allow_missing)
    if len(X) == 0:
        raise SystemExit(f"No rows read from {a.input}")
    selected_missing = [f for f in missing if f in info["selected_features"]]
    if missing:
        logger.warning(f"{len(missing)} trained-on column(s) missing, filled with the training "
                       f"median: {missing[:8]}" + (" — includes features the model relies on, "
                       "so predictions are less reliable" if selected_missing else ""))

    P, probs, rank = score(model, X)
    conf = None
    if a.confident is not None:
        lo, hi, cov = model.confident_cutoffs(a.confident)
        if lo is None:
            raise SystemExit(f"Confident mode cannot reach {100 * a.confident:.0f}% accuracy on "
                             f"this model's training data; try a lower --confident value.")
        conf = (lo, hi, cov)
        t, t_src = hi, f"confident mode, {100 * a.confident:.0f}% target"
        labels = np.where(probs >= hi, "defective", np.where(probs < lo, "clean", "uncertain"))
    else:
        t, t_src = resolve_threshold(model, probs, a.threshold, a.threshold_metric,
                                     a.target_recall, a.flag_top)
        labels = np.where(probs >= t, "defective", "clean")
    pred = (labels == "defective").astype(int)
    order = np.argsort(rank)

    out = a.output or os.path.splitext(a.input)[0] + "_predictions.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        head = ["module", "defect_probability", "prediction", "risk_rank"]
        if a.details:
            head += ["p_bilstm_transformer", "p_xgboost", "p_random_forest"]
        if y is not None:
            head += ["actual"]
        w.writerow(head)
        for i in order:
            row = [ids[i], f"{probs[i]:.4f}", labels[i], rank[i]]
            if a.details:
                row += [f"{v:.4f}" for v in P[i]]
            if y is not None:
                row += ["defective" if y[i] else "clean"]
            w.writerow(row)

    print(f"\nModel   : {a.model} (trained on {info.get('dataset', '?')}, "
          f"{info['n_modules']} modules, {info['trained_at']})")
    print(f"Input   : {a.input} — {len(probs)} modules")
    if conf:
        lo, hi, cov = conf
        print(f"Mode    : confident — 'clean' below {lo:.3f}, 'defective' from {hi:.3f}, "
              f"'uncertain' in between")
        print(f"          on cross-validated training data it answered {100 * cov:.0f}% of modules "
              f"with ~{100 * a.confident:.0f}% accuracy; review the 'uncertain' ones")
        n_unc = int((labels == "uncertain").sum())
        print(f"Result  : {int((labels == 'clean').sum())} clean, {int(pred.sum())} defective, "
              f"{n_unc} uncertain ({100 * n_unc / len(labels):.1f}%)")
    else:
        print(f"Cut-off : {t:.3f} ({t_src})")
        print(f"          {describe_operating_point(model, t)}")
        if t_src.startswith("accuracy-optimal"):
            miss = 1 - model.operating_point(t)["recall"]
            print(f"WARNING : accuracy mode misses about {100 * miss:.0f}% of defective modules. To "
                  f"find defects use --threshold_metric f1, --target_recall 0.8 or --flag_top 20.")
        print(f"Result  : {pred.sum()} predicted defective ({100 * pred.mean():.1f}%), "
              f"{len(pred) - pred.sum()} clean")
    print(f"Saved   : {out} (sorted by risk)")
    cv = info.get("cv_estimate")
    if cv:
        print(f"Expected on unseen modules at the default cut-off (10-fold CV on "
              f"{info.get('dataset')}): accuracy {cv['accuracy']:.3f}, recall {cv['recall']:.3f}, "
              f"precision {cv['precision']:.3f}, AUC {cv['auc']:.3f}")

    n = min(a.top, len(probs))
    if n:
        print(f"\nTop {n} riskiest modules:")
        for i in order[:n]:
            print(f"  {rank[i]:>4d}. {ids[i]:<40s} p={probs[i]:.3f}  "
                  f"{labels[i].upper() if labels[i] == 'defective' else labels[i]}")

    if conf and y is not None and len(np.unique(y)) == 2:
        from evaluation.metrics import selective_metrics

        s = selective_metrics(y, probs, conf[0], conf[1])
        print(f"\nInput has labels — confident mode answered {100 * s['coverage']:.1f}% of modules "
              f"with accuracy {s['accuracy_on_decided']:.3f}; {100 * s['defects_in_uncertain']:.0f}% "
              f"of defective modules are among the 'uncertain' ones")
    elif y is not None and len(np.unique(y)) == 2:
        m = compute_metrics(y, probs, t)
        print(f"\nInput has labels — accuracy {m['accuracy']:.3f}, precision {m['precision']:.3f}, "
              f"recall {m['recall']:.3f}, F1 {m['f1']:.3f}, AUC {m['auc']:.3f}, MCC {m['mcc']:.3f}")
        print("  (only meaningful if these modules were NOT in the training data)")
    return probs


if __name__ == "__main__":
    main()
