#!/usr/bin/env python3
"""Collect results/<DATASET>/results.json into results/summary.md (+ summary.csv).

Tables:
  1. Pooled out-of-fold metrics with 95% bootstrap CIs (primary: every module is
     predicted once by a model that never saw it; F1/precision/MCC from the
     summed confusion matrix)
  2. Mean +- sample std over the 10 folds
  3. Comparison with each base learner and RF+SMOTE (pooled)
  4. Effort-aware ranking (Recall@20% LOC, Popt) vs size-based baselines
  5. Significance vs RF+SMOTE: Nadeau-Bengio corrected t-test and Wilcoxon

Usage:  python summarize_results.py [--results_dir results] [--datasets CM1 JM1 ...]
"""

import os
import sys
import json
import argparse

OURS = "AFS-GAN+BiLSTM-T (Ours)"
POOLED_COLS = ["accuracy", "precision", "recall", "f1", "mcc", "auc", "pr_auc", "brier"]
FOLD_COLS = ["accuracy", "precision", "recall", "f1", "auc", "mcc", "fpr", "fnr"]
UPPER = {"auc": "AUC", "mcc": "MCC", "fpr": "FPR", "fnr": "FNR", "pr_auc": "PR-AUC", "f1": "F1"}


def _h(c):
    return UPPER.get(c, c.replace("_", " ").title())


def confident_section(results_dir, datasets, targets=(0.90, 0.95)):
    """Confident mode (answer only when sure) estimated from each run's
    oof_predictions.csv; each fold's cut-offs come from the other folds only."""
    import csv

    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from evaluation.metrics import selective_cv

    col = f"p[{OURS}]"
    rows_out = []
    for ds in datasets:
        f = os.path.join(results_dir, ds, "oof_predictions.csv")
        if not os.path.exists(f):
            continue
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows or col not in rows[0]:
            continue
        p = np.array([float(r[col]) for r in rows])
        y = np.array([int(r["actual"]) for r in rows])
        folds = np.array([int(r["fold"]) for r in rows])
        for t in targets:
            s = selective_cv(p, y, folds, t)
            rows_out.append((ds, t, s))
    if not rows_out:
        return []
    L = ["## 0b. Confident mode: answer only when sure", "",
         "The model answers \"clean\" or \"defective\" only when it is confident and marks "
         "the rest \"uncertain\" for review (`predict.py --confident 0.95`). Accuracy is "
         "measured on the answered modules only, so always read it with the share answered.", "",
         "| Dataset | Target | Accuracy on answered | Modules answered | Defects among \"uncertain\" |",
         "|---|---|---|---|---|"]
    for ds, t, s in rows_out:
        L.append(f"| {ds} | {int(100 * t)}% | {s['accuracy_on_decided']:.3f} | "
                 f"{100 * s['coverage']:.1f}% | {100 * s['defects_in_uncertain']:.0f}% |")
    for t in targets:
        sel = [s for _, tt, s in rows_out if tt == t]
        dec = sum(s["decided"] for s in sel)
        if dec:
            acc = sum(s["correct"] for s in sel) / dec
            L.append(f"| **All modules** | {int(100 * t)}% | **{acc:.3f}** | "
                     f"{100 * dec / sum(s['n'] for s in sel):.1f}% | |")
    return L + [""]


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--datasets", nargs="+", default=["CM1", "JM1", "KC1", "PC1", "MC2"])
    a = p.parse_args(argv)

    recs = {}
    for ds in a.datasets:
        f = os.path.join(a.results_dir, ds, "results.json")
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                recs[ds] = json.load(fh)
    if not recs:
        print("No results found.")
        return None

    crit = next(iter(recs.values()))["config"].get("threshold_metric", "?")
    L = [f"# AFS-GAN + BiLSTM-T + Meta-Learner — results (threshold criterion: {crit})", ""]

    pooled = {ds: r["summary"].get("pooled", {}).get(OURS) for ds, r in recs.items()}

    # 0. Accuracy in context: what a model that always says "clean" scores, and
    #    what each cut-off mode trades for its accuracy (fold means).
    L += ["## 0. Accuracy in context", "",
          "Most modules are clean, so a model that always answers \"clean\" already scores the "
          "defect-free share as accuracy while finding no defects. Read accuracy together with "
          "the share of defective modules caught (recall).", "",
          "| Dataset | Defective | Always \"clean\" accuracy | Accuracy mode: accuracy | gain | "
          "defects caught | F1 mode: accuracy | defects caught |",
          "|---|---|---|---|---|---|---|---|"]
    sums = []
    for ds, r in recs.items():
        s = r["summary"]
        base = s.get("always_clean_accuracy")
        if base is None and pooled[ds]:
            m = pooled[ds]
            base = (m["tn"] + m["fp"]) / (m["tn"] + m["fp"] + m["tp"] + m["fn"])
        bc = s.get("ours_by_threshold_criterion", {})
        if base is None or "accuracy" not in bc or "f1" not in bc:
            continue
        acc, f1m = bc["accuracy"], bc["f1"]
        row = (1 - base, base, acc["accuracy"]["mean"], acc["recall"]["mean"],
               f1m["accuracy"]["mean"], f1m["recall"]["mean"])
        sums.append(row)
        L.append(f"| {ds} | {100 * row[0]:.1f}% | {row[1]:.3f} | {row[2]:.3f} | {row[2] - row[1]:+.3f} | "
                 f"{100 * row[3]:.0f}% | {row[4]:.3f} | {100 * row[5]:.0f}% |")
    if sums:
        av = [sum(c) / len(sums) for c in zip(*sums)]
        L.append(f"| **Avg** | {100 * av[0]:.1f}% | {av[1]:.3f} | **{av[2]:.3f}** | {av[2] - av[1]:+.3f} | "
                 f"{100 * av[3]:.0f}% | {av[4]:.3f} | {100 * av[5]:.0f}% |")
    L.append("")
    L += confident_section(a.results_dir, list(recs))

    if any(pooled.values()):
        L += ["## 1. Pooled out-of-fold metrics (95% bootstrap CI)", "",
              "| Dataset | " + " | ".join(_h(c) for c in POOLED_COLS) + " |",
              "|" + "---|" * (len(POOLED_COLS) + 1)]
        for ds, r in recs.items():
            m = pooled[ds]
            if not m:
                continue
            ci = r["summary"].get("pooled_ci95", {}).get(OURS, {})
            cells = []
            for c in POOLED_COLS:
                v = f"{m[c]:.3f}"
                if c in ci:
                    v += f" ({ci[c][0]:.2f}–{ci[c][1]:.2f})"
                cells.append(v)
            L.append(f"| {ds} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## 2. Mean ± sample std over folds", "",
          "| Dataset | " + " | ".join(_h(c) for c in FOLD_COLS) + " |",
          "|" + "---|" * (len(FOLD_COLS) + 1)]
    means = {c: [] for c in FOLD_COLS}
    for ds, r in recs.items():
        agg = r["summary"]["ours"]
        L.append(f"| {ds} | " + " | ".join(f"{agg[c]['mean']:.3f} ± {agg[c]['std']:.3f}"
                                           for c in FOLD_COLS) + " |")
        for c in FOLD_COLS:
            means[c].append(agg[c]["mean"])
    L.append("| **Avg** | " + " | ".join(f"**{sum(v) / len(v):.3f}**" for v in means.values()) + " |")

    L += ["", "## 3. Comparison (pooled out-of-fold; fold means if pooled is unavailable)", "",
          "| Dataset | Model | Accuracy | Precision | Recall | F1 | AUC | MCC |",
          "|---|---|---|---|---|---|---|---|"]
    for ds, r in recs.items():
        s = r["summary"]
        if "pooled" in s:
            for name, m in s["pooled"].items():
                L.append(f"| {ds} | {name} | " + " | ".join(
                    f"{m[c]:.3f}" for c in ["accuracy", "precision", "recall", "f1", "auc", "mcc"]) + " |")
        else:
            models = {"Ours (stacked)": s["ours"], **{k: v for k, v in s["ablation_base_learners"].items()
                                                      if not k.startswith("AFS")}}
            if "baseline_rf_smote" in s:
                models["RF+SMOTE"] = s["baseline_rf_smote"]
            for name, agg in models.items():
                L.append(f"| {ds} | {name} | " + " | ".join(
                    f"{agg[c]['mean']:.3f}" for c in ["accuracy", "precision", "recall", "f1", "auc", "mcc"]) + " |")

    if any("effort_aware_pooled" in r["summary"] for r in recs.values()):
        L += ["", "## 4. Effort-aware ranking (effort = lines of code; pooled out-of-fold)", "",
              "Recall@20% LOC = share of defective modules found after reviewing 20% of all lines; "
              "Popt = 1 for the optimal order, 0.5 ≈ random. A model should beat the size baselines.", "",
              "| Dataset | Ranking | Recall@20% LOC | Popt | IFA | Recall@20% modules |",
              "|---|---|---|---|---|---|"]
        for ds, r in recs.items():
            e = r["summary"].get("effort_aware_pooled")
            if not e:
                continue
            ci = r["summary"].get("pooled_ci95", {}).get(OURS, {})
            for name, m in e.items():
                extra = (f" ({ci['popt'][0]:.2f}–{ci['popt'][1]:.2f})"
                         if name == OURS and "popt" in ci else "")
                L.append(f"| {ds} | {name} | {m['recall_at_20_effort']:.3f} | {m['popt']:.3f}{extra} | "
                         f"{m['ifa']} | {m['recall_at_20_modules']:.3f} |")

    if any("wilcoxon_vs_rf_smote" in r["summary"] for r in recs.values()):
        L += ["", "## 5. Ours vs RF+SMOTE, paired over folds", "",
              "Nadeau–Bengio corrected resampled t-test (accounts for overlapping CV training sets) "
              "and Wilcoxon signed-rank test; p < 0.05 = significant.", "",
              "| Dataset | Metric | Mean diff | Corrected t p | Wilcoxon p |", "|---|---|---|---|---|"]
        for ds, r in recs.items():
            wx = r["summary"].get("wilcoxon_vs_rf_smote", {})
            ct = r["summary"].get("corrected_ttest_vs_rf_smote", {})
            for m in ["f1", "mcc", "auc", "accuracy", "popt", "recall_at_20_effort"]:
                w = wx.get(m, {}).get("RF+SMOTE")
                if not w:
                    continue
                c = ct.get(m)
                cp = f"{c['p_value']:.3g}" + (" *" if c["significant"] else "") if c else "–"
                L.append(f"| {ds} | {m} | {w['mean_diff']:+.3f} | {cp} | {w['p_value']:.3g} |")

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.results_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(os.path.join(a.results_dir, "summary.csv"), "w", encoding="utf-8") as fh:
        cols = [f"{c}_mean,{c}_std" for c in FOLD_COLS] + [f"pooled_{c}" for c in POOLED_COLS] + \
               ["popt", "recall_at_20_effort"]
        fh.write("dataset," + ",".join(cols) + "\n")
        for ds, r in recs.items():
            s = r["summary"]
            vals = [f"{s['ours'][c]['mean']:.4f},{s['ours'][c]['std']:.4f}" for c in FOLD_COLS]
            pm = s.get("pooled", {}).get(OURS, {})
            vals += [f"{pm[c]:.4f}" if c in pm else "" for c in POOLED_COLS]
            em = s.get("effort_aware_pooled", {}).get(OURS, {})
            vals += [f"{em[c]:.4f}" if c in em else "" for c in ["popt", "recall_at_20_effort"]]
            fh.write(ds + "," + ",".join(vals) + "\n")
    print(md)
    return md


if __name__ == "__main__":
    main()
