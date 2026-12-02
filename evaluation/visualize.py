"""Plots: ROC, precision-recall, effort curve, calibration, confusion matrix,
training curves, AFS feature importance, cross-attention heatmap. All figures are
saved as PNG under out_dir."""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    roc_curve, roc_auc_score, confusion_matrix, precision_recall_curve, average_precision_score,
)


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc(y_true, probs, dataset, out_dir, extra: dict = None, fname="roc.png", title="ROC"):
    fig, ax = plt.subplots(figsize=(5, 5))
    curves = {"AFS-GAN+BiLSTM-T (stacked)": probs}
    curves.update(extra or {})
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, lw=2 if "stacked" in name else 1.2,
                label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"{title} — {dataset}"); ax.legend(loc="lower right", fontsize=8)
    return _save(fig, out_dir, fname)


def plot_confusion_matrix(y_true, y_pred, dataset, out_dir, fname="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Clean", "Defective"]); ax.set_yticklabels(["Clean", "Defective"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion — {dataset}")
    return _save(fig, out_dir, fname)


def plot_pr(y_true, curves: dict, dataset, out_dir, fname="pr_curve.png"):
    """Precision-recall curves; the dashed line is the defect rate (a random ranker)."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for i, (name, p) in enumerate(curves.items()):
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax.plot(rec, prec, lw=2 if i == 0 else 1.2,
                label=f"{name} (AP={average_precision_score(y_true, p):.3f})")
    ax.axhline(np.mean(y_true), color="k", ls="--", lw=0.8, label="random")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-recall — {dataset}"); ax.legend(loc="upper right", fontsize=8)
    return _save(fig, out_dir, fname)


def plot_effort_curve(curves: dict, dataset, out_dir, fname="effort_curve.png"):
    """Share of defective modules found vs share of lines inspected.
    ``curves``: {name: (x, y)} from evaluation.metrics.effort_curve."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, (name, (x, y)) in enumerate(curves.items()):
        style = {"lw": 2} if i == 0 else {"lw": 1.2}
        if name.lower().startswith("optimal"):
            style = {"lw": 1, "ls": ":", "color": "k"}
        ax.plot(x, y, label=name, **style)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="random")
    ax.axvline(0.2, color="grey", lw=0.6)
    ax.set_xlabel("Share of lines of code inspected"); ax.set_ylabel("Share of defective modules found")
    ax.set_title(f"Effort curve — {dataset}"); ax.legend(loc="lower right", fontsize=8)
    return _save(fig, out_dir, fname)


def plot_calibration(y_true, probs, dataset, out_dir, n_bins=10, fname="calibration.png"):
    """Reliability diagram: mean predicted probability vs observed defect rate per bin."""
    y = np.asarray(y_true); p = np.asarray(probs)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    mp = [p[idx == b].mean() for b in range(n_bins) if (idx == b).any()]
    oy = [y[idx == b].mean() for b in range(n_bins) if (idx == b).any()]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.plot(mp, oy, "o-", lw=1.5, label=f"model (Brier={np.mean((p - y) ** 2):.3f})")
    ax.set_xlabel("Predicted P(defective)"); ax.set_ylabel("Observed defect rate")
    ax.set_title(f"Calibration — {dataset}"); ax.legend(loc="upper left", fontsize=8)
    return _save(fig, out_dir, fname)


def plot_training_curves(train_loss, val_auc, dataset, out_dir, early_stop=None):
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(train_loss, label="train loss", color="tab:blue")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(val_auc, label="val AUC", color="tab:orange")
    ax2.set_ylabel("validation AUC")
    if early_stop is not None:
        ax1.axvline(early_stop, color="grey", ls="--", lw=0.8, label="best epoch")
    ax1.set_title(f"BiLSTM-Transformer training — {dataset}")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    return _save(fig, out_dir, "training_curves.png")


def plot_feature_importance(rho, mi, shap_scores, feature_names, selected_idx,
                            out_dir, dataset):
    order = np.argsort(-rho)
    names = [feature_names[i] for i in order]
    sel = set(int(i) for i in selected_idx)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.25 * len(order))))
    colors = ["tab:green" if i in sel else "tab:gray" for i in order]
    ax.barh(range(len(order)), rho[order], color=colors)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("AFS-SHAP joint score ρ (green = selected)")
    ax.set_title(f"AFS-SHAP feature ranking — {dataset} (K*={len(sel)})")
    return _save(fig, out_dir, "feature_importance.png")


def plot_attention_heatmap(A, feature_names, dataset, out_dir):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(A, cmap="viridis")
    ax.set_xticks(range(len(feature_names))); ax.set_yticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=6)
    ax.set_yticklabels(feature_names, fontsize=6)
    ax.set_xlabel("BiLSTM key (feature token)"); ax.set_ylabel("Transformer query")
    ax.set_title(f"Cross-attention — {dataset}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, out_dir, "attention_heatmap.png")
