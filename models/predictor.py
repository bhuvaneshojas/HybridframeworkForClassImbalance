"""HybridDefectPredictor — the trained AFS-GAN + BiLSTM-Transformer + Meta-Learner
pipeline as one object that can be fitted, saved, loaded and used for prediction.

    model = HybridDefectPredictor(args).fit(X, y, feature_names)
    model.save("saved_models/kc1.afsgan.zip")

    model = HybridDefectPredictor.load("saved_models/kc1.afsgan.zip")
    probs = model.predict_proba(X_new)          # P(defective) per module
    labels = model.predict(X_new)               # 1 = defective, 0 = clean

Fitting does exactly what one outer fold of the evaluation does
(training/pipeline.py), on all the data it is given:

  Phase 1   Preprocessor fitted on X
  Phase 2a  AFS-SHAP selects K* features
  inner     F-fold cross-fitting: per fold a cWGAN-GP (Phase 2b) augments the
            fold's training part and a BiLSTM-Transformer (Phase 3) is trained;
            XGBoost and RF give out-of-fold probabilities too
  Phase 4   XGBoost + RF refitted on all of X; logistic meta-learner fitted on the
            out-of-fold probabilities; decision threshold chosen on
            cross-validated meta probabilities.

At prediction time the BiLSTM-T probability is the mean of the F inner-fold
networks.

The cross-validated meta probabilities of the training modules are kept as
"calibration" data: they tell, for any cut-off, which share of defective modules
the model is expected to catch (recall) and how many flagged modules are really
defective (precision) — see operating_point() and threshold_for().
"""

import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from data.preprocessing import Preprocessor
from data.afs_shap import AFSSHAPSelector
from data.dcgan import augment_dcgan
from data.sequencer import SequenceBuilder
from models.deep_head import BiLSTMTransformerClassifier
from models.meta_learner import build_xgboost, build_random_forest, StackedEnsemble
from training.trainer import Trainer
from evaluation.metrics import select_threshold, THRESHOLD_CRITERIA
from utils.logger import get_logger

logger = get_logger("afs_gan")
LEARNERS = ["BiLSTM-T", "XGBoost", "RF"]

# Hyperparameters needed to rebuild the network when a bundle is loaded.
_ARCH_KEYS = ["hidden_dim", "d_model", "n_heads", "d_ff", "transformer_layers",
              "bilstm_layers", "dropout"]


def _build_net(K, cfg):
    return BiLSTMTransformerClassifier(
        input_dim=K, hidden_dim=cfg["hidden_dim"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], num_layers=cfg["transformer_layers"],
        bilstm_layers=cfg["bilstm_layers"], dropout=cfg["dropout"],
    )


class HybridDefectPredictor:
    def __init__(self, args=None):
        self.args = args

    # ── fitting ──────────────────────────────────────────────────────────────
    def _train_deep(self, X_fit, y_fit, X_es, y_es, seed):
        a = self.args
        if a.gan_ratio > 0:
            X_aug, y_aug = augment_dcgan(
                X_fit, y_fit, latent_dim=a.latent_dim, hidden=a.gan_hidden,
                gp_lambda=a.gp_lambda, lr_g=a.lr_g, lr_d=a.lr_d, steps=a.gan_steps,
                batch_size=a.gan_batch, n_critic=a.n_critic, ratio=a.gan_ratio,
                device=a.device, seed=seed, verbose=a.verbose,
            )
        else:
            X_aug, y_aug = X_fit, y_fit
        seq = SequenceBuilder()
        trainer = Trainer(
            _build_net(self.K_, vars(a)), lr=a.lr, weight_decay=a.weight_decay,
            max_epochs=a.max_epochs, patience=a.patience, batch_size=a.batch_size,
            grad_clip=a.grad_clip, device=a.device, seed=seed,
            balanced=not getattr(a, "no_class_weight", False),
        )
        trainer.fit(seq.build(X_aug), y_aug, seq.build(X_es), y_es, verbose=a.verbose)
        return trainer

    def fit(self, X, y, feature_names, seed=None):
        a = self.args
        seed = a.seed if seed is None else seed
        y = np.asarray(y).astype(np.int64)
        if len(np.unique(y)) != 2:
            raise ValueError("Training data must contain both defective and clean modules.")
        self.feature_names_in_ = list(feature_names)
        self.device = a.device

        # Phase 1 + 2a
        self.prep_ = Preprocessor(iqr_k=a.iqr_k, log_transform=not a.no_log)
        Xn = self.prep_.fit_transform(X, feature_names)
        self.selector_ = AFSSHAPSelector(
            alpha=a.afs_alpha, k_max=a.k_max if a.k_max > 0 else None, k_min=a.k_min,
            n_trees=a.afs_trees, pac_lambda=a.pac_lambda, random_state=seed,
        )
        Xs = self.selector_.fit_transform(Xn, y, self.prep_.feature_names_out_)
        self.K_ = Xs.shape[1]
        logger.info(f"  AFS-SHAP: K*={self.K_}/{Xn.shape[1]} -> "
                    f"{self.selector_.selected_names_[:6]}{'...' if self.K_ > 6 else ''}")
        bal = not getattr(a, "no_class_weight", False)
        spw = float((y == 0).sum() / max((y == 1).sum(), 1)) if bal else 1.0

        # Inner cross-fitting
        F = a.meta_cv_folds
        oof = np.zeros((len(y), 3))
        self.deep_models_, self.deep_fallbacks_, self.deep_histories_ = [], [], []
        deep_val_aucs = []
        inner = StratifiedKFold(F, shuffle=True, random_state=seed)
        for j, (itr, iva) in enumerate(inner.split(Xs, y)):
            s = seed + j
            X_fit, X_es, y_fit, y_es = train_test_split(
                Xs[itr], y[itr], test_size=a.es_frac, stratify=y[itr], random_state=s)
            try:
                tr = self._train_deep(X_fit, y_fit, X_es, y_es, s)
                oof[iva, 0] = tr.predict_proba(SequenceBuilder().build(Xs[iva]))
                tr.model.eval()
                self.deep_models_.append(tr.model)
                self.deep_histories_.append(tr.history)
                deep_val_aucs.append(tr.best_val_auc)
                self.last_trainer_ = tr
            except RuntimeError as e:  # e.g. CUDA OOM — keep going with an RF stand-in
                logger.warning(f"  BiLSTM-T failed on inner fold {j} ({e}); using RF proxy")
                rf_proxy = build_random_forest(a.rf_trees, s, balanced=bal).fit(Xs[itr], y[itr])
                oof[iva, 0] = rf_proxy.predict_proba(Xs[iva])[:, 1]
                self.deep_fallbacks_.append(rf_proxy)

            xgb = build_xgboost(a.xgb_trees, a.xgb_lr, a.xgb_depth, spw, s)
            oof[iva, 1] = xgb.fit(Xs[itr], y[itr]).predict_proba(Xs[iva])[:, 1]
            rf = build_random_forest(a.rf_trees, s, balanced=bal)
            oof[iva, 2] = rf.fit(Xs[itr], y[itr]).predict_proba(Xs[iva])[:, 1]

        # Phase 4
        self.xgb_ = build_xgboost(a.xgb_trees, a.xgb_lr, a.xgb_depth, spw, seed).fit(Xs, y)
        self.rf_ = build_random_forest(a.rf_trees, seed, balanced=bal).fit(Xs, y)
        self.ensemble_ = StackedEnsemble(C=a.meta_C, seed=seed, learner_names=LEARNERS).fit(oof, y)
        meta_oof = self.ensemble_.oof_meta_proba(oof, y, n_folds=F)
        self.thresholds_ = {c: select_threshold(meta_oof, y, c) for c in THRESHOLD_CRITERIA}
        self.threshold_metric_ = a.threshold_metric
        self.threshold_ = self.thresholds_[a.threshold_metric]
        emp_err = float(np.mean((meta_oof >= self.threshold_) != y))
        self.pac_bayes_bound_ = self.ensemble_.pac_bayes_bound(n=len(y), emp_error=emp_err)
        self.oof_ = oof
        self.meta_oof_, self.calib_y_ = meta_oof, y
        self.deep_val_auc_ = float(np.mean(deep_val_aucs)) if deep_val_aucs else float("nan")
        self.info_ = {
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_modules": int(len(y)), "n_defective": int(y.sum()),
            "k_star": int(self.K_), "selected_features": list(self.selector_.selected_names_),
            "meta_weights": self.ensemble_.weights_, "threshold": float(self.threshold_),
            "threshold_metric": self.threshold_metric_,
        }
        return self

    # ── prediction ───────────────────────────────────────────────────────────
    def _features(self, X):
        return self.selector_.transform(self.prep_.transform(X))

    @torch.no_grad()
    def base_probas(self, X) -> np.ndarray:
        """(n, 3) probabilities from BiLSTM-T, XGBoost and RF."""
        Xs = self._features(X)
        S = torch.as_tensor(SequenceBuilder().build(Xs), device=self.device)
        members = []
        for net in self.deep_models_:
            net.to(self.device).eval()
            members.append(torch.cat([torch.sigmoid(net(S[i:i + 8192]))
                                      for i in range(0, len(S), 8192)]).cpu().numpy())
        members += [m.predict_proba(Xs)[:, 1] for m in self.deep_fallbacks_]
        deep = np.mean(members, axis=0)
        return np.column_stack([deep, self.xgb_.predict_proba(Xs)[:, 1],
                                self.rf_.predict_proba(Xs)[:, 1]])

    def predict_proba(self, X) -> np.ndarray:
        """P(defective) for each module (rows of X, in feature_names_in_ order)."""
        return self.ensemble_.predict_proba(self.base_probas(X))

    def predict(self, X, threshold=None) -> np.ndarray:
        t = self.threshold_ if threshold is None else threshold
        return (self.predict_proba(X) >= t).astype(int)

    # ── operating points (from cross-validated training predictions) ─────────
    def operating_point(self, threshold: float) -> dict:
        """Expected recall / precision / share flagged at ``threshold``, measured on
        the cross-validated (never-seen-in-fit) training predictions."""
        p, y = self.meta_oof_, self.calib_y_
        flag = p >= threshold
        tp = int((flag & (y == 1)).sum())
        return {"threshold": float(threshold),
                "recall": tp / max(int(y.sum()), 1),
                "precision": tp / max(int(flag.sum()), 1) if flag.any() else float("nan"),
                "flagged_share": float(flag.mean()),
                "false_alarm_rate": float((flag & (y == 0)).sum() / max(int((y == 0).sum()), 1))}

    def confident_cutoffs(self, target: float = 0.95):
        """(t_lo, t_hi, coverage) for confident mode: answer "clean" below t_lo,
        "defective" at/above t_hi and "uncertain" in between, so that about
        ``target`` of the answered modules are right. Chosen on the cross-validated
        training predictions; (None, None, 0) if the target is out of reach."""
        from evaluation.metrics import select_confident

        return select_confident(self.meta_oof_, self.calib_y_, target)

    def threshold_for(self, recall: float = None) -> float:
        """Highest cut-off whose expected recall is at least ``recall``."""
        p, y = self.meta_oof_, self.calib_y_
        pos = np.sort(p[y == 1])[::-1]
        if not len(pos):
            return self.threshold_
        k = int(np.ceil(np.clip(recall, 0, 1) * len(pos)))
        return float(pos[max(k, 1) - 1])

    # ── persistence ──────────────────────────────────────────────────────────
    def save(self, path: str, extra: dict = None):
        """Write a safe bundle (zip of JSON + NumPy arrays; no pickle)."""
        from models.bundle import save_bundle

        return save_bundle(self, path, extra=extra, arch_keys=_ARCH_KEYS)

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        """Load a bundle written by save(). Safe: nothing in the file is executed."""
        from models.bundle import load_bundle

        return load_bundle(path, device=device)
