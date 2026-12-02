"""Tabular -> token sequence.

Each module is a vector of K AFS-selected metrics. Static-code-metric
datasets have no real version history, so instead of fabricating one
(jittered copies of the same row carry no information) every *metric*
becomes one time step. Features arrive in descending AFS-SHAP relevance
order, which gives the BiLSTM a consistent, meaningful scan order: from the
most to the least defect-relevant metric.

Output shape: (n, T=K, 1). The model's per-feature tokenizer lifts each
scalar to a d_model-dim embedding.
"""

import numpy as np


class SequenceBuilder:
    def __init__(self, order=None):
        # Optional explicit permutation of the K columns; None keeps AFS order.
        self.order = order

    def build(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.order is not None:
            X = X[:, self.order]
        return X[:, :, None]
