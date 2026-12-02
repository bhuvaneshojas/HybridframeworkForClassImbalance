"""Phase 4 — Stacked-ensemble meta-learner.

Base learners: BiLSTM-Transformer, XGBoost, Random Forest.
Meta-model: L2-regularised logistic regression on the base learners'
out-of-fold log-odds.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def build_xgboost(n_estimators=400, learning_rate=0.03, max_depth=4,
                  scale_pos_weight=1.0, seed=42, n_jobs=-1):
    import xgboost as xgb

    return xgb.XGBClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight, tree_method="hist",
        eval_metric="logloss", random_state=seed, n_jobs=n_jobs, verbosity=0,
    )


def build_random_forest(n_estimators=300, seed=42, n_jobs=-1, balanced=True):
    """sklearn RandomForest; falls back to XGBoost's RF mode if sklearn.ensemble
    cannot be imported (e.g. its DLLs are blocked by Windows Application Control)."""
    try:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample" if balanced else None, random_state=seed,
            n_jobs=n_jobs,
        )
    except ImportError:
        import xgboost as xgb

        return xgb.XGBRFClassifier(
            n_estimators=n_estimators, max_depth=12, subsample=0.8,
            colsample_bynode=0.6, tree_method="hist", random_state=seed,
            n_jobs=n_jobs, verbosity=0,
        )


def _logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


class StackedEnsemble:
    def __init__(self, C: float = 1.0, seed: int = 42,
                 learner_names=("BiLSTM-T", "XGBoost", "RF")):
        self.C = C
        self.seed = seed
        self.learner_names = list(learner_names)

    def _new_meta(self):
        return LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)

    def fit(self, P: np.ndarray, y: np.ndarray):
        """P: (n, m) out-of-fold base-learner probabilities."""
        self.meta_ = self._new_meta().fit(_logit(P), y)
        self.weights_ = dict(zip(self.learner_names, self.meta_.coef_[0].tolist()))
        self.intercept_ = float(self.meta_.intercept_[0])
        return self

    def predict_proba(self, P: np.ndarray) -> np.ndarray:
        return self.meta_.predict_proba(_logit(P))[:, 1]

    def oof_meta_proba(self, P: np.ndarray, y: np.ndarray, n_folds: int = 5) -> np.ndarray:
        """Cross-validated meta probabilities, used for threshold selection
        so the threshold never sees the samples it is evaluated on."""
        out = np.zeros(len(y))
        n_folds = max(2, min(n_folds, int(np.bincount(y).min())))
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=self.seed)
        for tr, va in skf.split(P, y):
            m = self._new_meta().fit(_logit(P[tr]), y[tr])
            out[va] = m.predict_proba(_logit(P[va]))[:, 1]
        return out

    def pac_bayes_bound(self, n: int, emp_error: float, delta: float = 0.05,
                        prior_sigma: float = 10.0) -> float:
        """McAllester PAC-Bayes bound for the meta-model.

        Posterior Q = N(w, s^2 I) with s = prior_sigma / sqrt(n) around the
        fitted weights; prior P = N(0, prior_sigma^2 I).
        """
        w = np.concatenate([self.meta_.coef_[0], self.meta_.intercept_])
        k = len(w)
        s2, p2 = (prior_sigma ** 2) / n, prior_sigma ** 2
        kl = 0.5 * (k * s2 / p2 + (w @ w) / p2 - k + k * np.log(p2 / s2))
        self.pac_bound_ = float(emp_error + np.sqrt((kl + np.log(2 * np.sqrt(n) / delta)) / (2 * n)))
        return self.pac_bound_
