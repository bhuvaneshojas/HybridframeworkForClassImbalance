"""Phase 2a — AFS-SHAP adaptive feature selection.

Joint relevance score for feature j:

    rho_j = alpha * MI~(X_j; Y) + (1 - alpha) * |SHAP|~_j

where ~ denotes min-max normalisation to [0, 1]. SHAP values are exact
TreeSHAP contributions from a gradient-boosted model (XGBoost
``pred_contribs``), so the ``shap`` package is not required.

K* is chosen greedily over the rho-ranked features by maximising a
PAC-style penalised cross-validated AUC:

    J(k) = AUC_cv(k) - lambda * sqrt( (k ln d + ln(1/delta)) / (2 n) )

The penalty is the Occam/PAC generalisation term for a hypothesis class
indexed by k-feature subsets; it breaks near-ties in favour of fewer features.
"""

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def _minmax(v):
    v = np.asarray(v, dtype=np.float64)
    rng = v.max() - v.min()
    return (v - v.min()) / rng if rng > 0 else np.ones_like(v)


def _xgb(n_trees, seed, n_jobs=-1):
    import xgboost as xgb

    return xgb.XGBClassifier(
        n_estimators=n_trees, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="logloss", random_state=seed, n_jobs=n_jobs, verbosity=0,
    )


class AFSSHAPSelector:
    def __init__(self, alpha: float = 0.6, k_max=None, k_min: int = 3,
                 n_trees: int = 100, cv_folds: int = 3, pac_lambda: float = 0.05,
                 delta: float = 0.05, random_state: int = 42):
        self.alpha = alpha
        self.k_max = k_max
        self.k_min = k_min
        self.n_trees = n_trees
        self.cv_folds = cv_folds
        self.pac_lambda = pac_lambda
        self.delta = delta
        self.random_state = random_state

    # ------------------------------------------------------------------
    def _scores(self, X, y):
        mi = mutual_info_classif(X, y, discrete_features=False,
                                 random_state=self.random_state)
        model = _xgb(self.n_trees, self.random_state).fit(X, y)
        import xgboost as xgb

        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        shap_abs = np.abs(contribs[:, :-1]).mean(axis=0)  # drop bias column
        return mi, shap_abs

    def _cv_auc(self, X, y):
        skf = StratifiedKFold(self.cv_folds, shuffle=True, random_state=self.random_state)
        aucs = []
        for tr, va in skf.split(X, y):
            m = _xgb(self.n_trees, self.random_state).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        return float(np.mean(aucs))

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names=None):
        n, d = X.shape
        self.feature_names_ = list(feature_names) if feature_names is not None \
            else [f"f{j}" for j in range(d)]
        self.mi_scores_, self.shap_scores_ = self._scores(X, y)
        self.rho_ = self.alpha * _minmax(self.mi_scores_) + \
            (1 - self.alpha) * _minmax(self.shap_scores_)
        order = np.argsort(-self.rho_)

        k_lo = min(self.k_min, d)
        k_hi = d if not self.k_max else min(self.k_max, d)
        if self.k_max and self.k_max <= self.k_min:  # fixed K requested
            ks = [k_hi]
        else:
            step = 1 if (k_hi - k_lo) <= 25 else 2
            ks = sorted(set(list(range(k_lo, k_hi + 1, step)) + [k_hi]))

        self.k_curve_ = {}
        best_k, best_j = ks[-1], -np.inf
        min_class = np.bincount(y).min()
        for k in ks:
            if min_class >= self.cv_folds and len(ks) > 1:
                auc = self._cv_auc(X[:, order[:k]], y)
            else:
                auc = 0.5
            pen = np.sqrt((k * np.log(max(d, 2)) + np.log(1 / self.delta)) / (2 * n))
            j = auc - self.pac_lambda * pen
            self.k_curve_[int(k)] = {"auc": auc, "penalty": float(pen), "score": float(j)}
            if j > best_j:
                best_k, best_j = k, j
        self.k_star_ = int(best_k)
        self.pac_bound_ = float(np.sqrt(
            (self.k_star_ * np.log(max(d, 2)) + np.log(1 / self.delta)) / (2 * n)))
        # Selected features stay in descending-rho order; the sequence
        # builder relies on this ordering.
        self.selected_indices_ = order[: self.k_star_]
        self.selected_names_ = [self.feature_names_[i] for i in self.selected_indices_]
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]

    def fit_transform(self, X, y, feature_names=None):
        return self.fit(X, y, feature_names).transform(X)
