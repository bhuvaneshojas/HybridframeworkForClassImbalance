"""One outer-CV fold of the full AFS-GAN + BiLSTM-Transformer + Meta-Learner pipeline.

The model is fitted on the outer TRAINING fold only (see models/predictor.py for
every step: preprocessing, AFS-SHAP, inner cross-fitting with a cWGAN-GP and a
BiLSTM-T per inner fold, XGBoost + RF, meta-learner, threshold chosen on
cross-validated training predictions). The outer test fold is scored exactly once.

This is the same fit that train.py runs on a whole dataset, so the cross-validated
numbers estimate how the saved end-product model performs on unseen modules.
"""

import numpy as np

from models.predictor import HybridDefectPredictor, LEARNERS
from evaluation.metrics import compute_metrics, select_threshold
from utils.logger import get_logger

logger = get_logger("afs_gan")


def run_fold(X_train, y_train, X_test, y_test, feature_names, args, fold_idx: int) -> dict:
    seed = args.seed + 1000 * fold_idx
    model = HybridDefectPredictor(args).fit(X_train, y_train, feature_names, seed=seed)

    P_test = model.base_probas(X_test)
    final = model.ensemble_.predict_proba(P_test)
    theta = model.threshold_
    metrics = compute_metrics(y_test, final, theta)
    by_criterion = {c: compute_metrics(y_test, final, t) for c, t in model.thresholds_.items()}

    # Ablation: each base learner alone (own OOF-chosen threshold)
    base, base_t = {}, []
    for i, name in enumerate(LEARNERS):
        t = select_threshold(model.oof_[:, i], y_train, args.threshold_metric)
        base[name] = compute_metrics(y_test, P_test[:, i], t)
        base_t.append(t)

    w = model.ensemble_.weights_
    logger.info(
        f"  Fold {fold_idx + 1}: acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
        f"auc={metrics['auc']:.4f} mcc={metrics['mcc']:.4f} fpr={metrics['fpr']:.4f} "
        f"fnr={metrics['fnr']:.4f} | meta w={ {k: round(v, 2) for k, v in w.items()} }"
    )

    return {
        "metrics": metrics,
        "by_criterion": by_criterion,
        "base_learners": base,
        "thresholds": model.thresholds_,
        "k_star": model.K_,
        "selected_features": list(model.selector_.selected_names_),
        "meta_weights": w,
        "pac_bayes_bound": model.pac_bayes_bound_,
        "afs_pac_term": model.selector_.pac_bound_,
        "deep_val_auc": model.deep_val_auc_,
        # for plots
        "_y_test": y_test, "_final": final, "_P_test": P_test, "_base_t": base_t,
        "_selector": model.selector_, "_names": model.prep_.feature_names_out_,
        "_trainer": getattr(model, "last_trainer_", None), "_X_te": model._features(X_test),
    }
