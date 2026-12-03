"""Minimal SMOTE (Chawla et al., 2002) used by the RF+SMOTE baseline.

Self-contained so the baseline does not depend on imbalanced-learn.
"""

import numpy as np


def smote(X, y, k=5, ratio=1.0, seed=42):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    Xp = X[y == 1]
    n_pos, n_neg = len(Xp), int((y == 0).sum())
    n_new = int(round(ratio * n_neg)) - n_pos
    if n_new <= 0 or n_pos < 2:
        return X, y
    k = min(k, n_pos - 1)
    d2 = ((Xp[:, None, :] - Xp[None, :, :]) ** 2).sum(-1) if n_pos <= 4000 else None
    if d2 is None:  # very large minority: chunked neighbours
        nn_idx = np.empty((n_pos, k), dtype=int)
        for s in range(0, n_pos, 512):
            blk = ((Xp[s:s + 512, None, :] - Xp[None, :, :]) ** 2).sum(-1)
            nn_idx[s:s + 512] = np.argsort(blk, axis=1)[:, 1:k + 1]
    else:
        nn_idx = np.argsort(d2, axis=1)[:, 1:k + 1]
    base = rng.integers(0, n_pos, n_new)
    nb = nn_idx[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    X_new = Xp[base] + gap * (Xp[nb] - Xp[base])
    return np.vstack([X, X_new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])
