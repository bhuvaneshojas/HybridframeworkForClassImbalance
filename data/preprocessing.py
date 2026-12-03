"""Phase 1 — Preprocessing: median imputation -> log transform -> IQR clipping -> z-score.

All statistics are fitted on the training fold only.
"""

import numpy as np


class Preprocessor:
    def __init__(self, iqr_k: float = 1.5, log_transform: bool = True, eps: float = 1e-8):
        self.iqr_k = iqr_k
        self.log_transform = log_transform
        self.eps = eps

    @staticmethod
    def _slog(X):
        # Static code metrics are non-negative and heavy-tailed; a signed
        # log1p compresses the tail while preserving order.
        return np.sign(X) * np.log1p(np.abs(X))

    def fit(self, X: np.ndarray, feature_names=None):
        X = np.asarray(X, dtype=np.float64)
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        Xi = self._impute(X)
        if self.log_transform:
            Xi = self._slog(Xi)
        q1, q3 = np.percentile(Xi, [25, 75], axis=0)
        iqr = q3 - q1
        self.lo_ = q1 - self.iqr_k * iqr
        self.hi_ = q3 + self.iqr_k * iqr
        # Columns whose IQR is 0 (mostly-zero metrics) would be flattened by
        # clipping — leave them unclipped.
        flat = iqr <= self.eps
        self.lo_[flat] = -np.inf
        self.hi_[flat] = np.inf
        Xc = np.clip(Xi, self.lo_, self.hi_)
        self.mean_ = Xc.mean(axis=0)
        self.std_ = Xc.std(axis=0)
        self.kept_ = np.where(self.std_ > self.eps)[0]  # drop constant columns
        if feature_names is not None:
            self.feature_names_out_ = [feature_names[i] for i in self.kept_]
        return self

    def _impute(self, X):
        X = X.copy()
        mask = np.isnan(X)
        if mask.any():
            X[mask] = np.take(self.medians_, np.where(mask)[1])
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self._impute(np.asarray(X, dtype=np.float64))
        if self.log_transform:
            X = self._slog(X)
        X = np.clip(X, self.lo_, self.hi_)
        X = (X - self.mean_) / np.where(self.std_ > self.eps, self.std_, 1.0)
        return X[:, self.kept_].astype(np.float32)

    def fit_transform(self, X, feature_names=None):
        return self.fit(X, feature_names).transform(X)
