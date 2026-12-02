"""NASA PROMISE / MDP dataset loader (.arff or .csv) + synthetic fallback."""

import os
import re
import numpy as np

# Columns that describe a module but are not metrics (written by extract_metrics.py
# / mine_git.py). They are never used as features.
META_COLUMNS = {"module", "file", "path", "function", "name", "class", "id", "start_line",
                "end_line", "language", "release", "commit", "fix_commits"}
_LABEL_GUESSES = ["defective", "defects", "bug", "bugs", "label", "class", "buggy", "problems"]

_POSITIVE = {"y", "yes", "true", "t", "1", "defective", "buggy", "bug", "1.0"}
_NEGATIVE = {"n", "no", "false", "f", "0", "clean", "0.0"}


def _label_to_int(v: str) -> int:
    s = v.strip().strip("'\"").lower()
    if s in _POSITIVE:
        return 1
    if s in _NEGATIVE:
        return 0
    try:  # e.g. bug counts in some PROMISE files
        return int(float(s) > 0)
    except ValueError as e:
        raise ValueError(f"Unrecognised class label: {v!r}") from e


def _to_float(v: str) -> float:
    s = v.strip().strip("'\"")
    if s in ("?", "", "nan", "NaN"):
        return np.nan
    return float(s)


def _parse_arff(path: str):
    names, rows, in_data = [], [], False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if not in_data:
                if low.startswith("@attribute"):
                    m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)", line, re.I)
                    names.append(m.group(1).strip("'\""))
                elif low.startswith("@data"):
                    in_data = True
                continue
            if line.startswith("{"):
                raise ValueError("Sparse ARFF is not supported")
            rows.append([c for c in line.split(",")])
    return names, rows


def _parse_csv(path: str):
    import csv

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        names = next(reader)
        rows = [r for r in reader if r]
    return names, rows


def read_table(path: str):
    """Raw (column names, rows of strings) from an .arff or .csv file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download the NASA MDP datasets (see README) "
            f"or run with --synthetic."
        )
    if path.lower().endswith(".csv"):
        return _parse_csv(path)
    return _parse_arff(path)


def load_for_prediction(path: str, feature_names: list, label_name: str = None,
                        id_column: str = None, allow_missing: bool = False):
    """Read modules to score, matching columns to ``feature_names`` by name
    (case-insensitive, any order). Extra columns are ignored.

    Returns X (n, d) in ``feature_names`` order, y (or None when the file has no
    label column), ids (list of str), and the names of features that were missing
    from the file (filled with NaN, i.e. the training median).
    """
    names, rows = read_table(path)
    names = [n.strip() for n in names]
    lookup = {n.lower(): i for i, n in enumerate(names)}
    rows = [r for r in rows if len(r) == len(names)]

    missing = [f for f in feature_names if f.lower() not in lookup]
    if missing and not allow_missing:
        raise ValueError(
            f"{path} lacks {len(missing)} column(s) the model was trained on: "
            f"{missing[:8]}{'...' if len(missing) > 8 else ''}. "
            f"Pass --allow_missing to fill them with the training median."
        )
    X = np.full((len(rows), len(feature_names)), np.nan)
    for j, f in enumerate(feature_names):
        i = lookup.get(f.lower())
        if i is not None:
            X[:, j] = [_to_float(r[i]) for r in rows]

    y = None
    if label_name and label_name.lower() in lookup:
        li = lookup[label_name.lower()]
        y = np.array([_label_to_int(r[li]) for r in rows], dtype=np.int64)

    if id_column:
        if id_column.lower() not in lookup:
            raise ValueError(f"id column {id_column!r} not found in {path}")
        ii = lookup[id_column.lower()]
        ids = [r[ii].strip().strip("'\"") for r in rows]
    else:
        ids = [str(k + 1) for k in range(len(rows))]
    return X, y, ids, missing


def load_arff(path: str, dedup: bool = False):
    """Load a PROMISE dataset.

    The last column is taken as the class label. Missing values (``?``) are
    returned as NaN and handled by the Preprocessor.

    Parameters
    ----------
    dedup : drop exact duplicate rows and rows whose identical feature
            vector appears with conflicting labels (Shepperd et al., 2013).

    Returns
    -------
    X : (n, d) float64, y : (n,) int64, feature_names : list[str]
    """
    names, rows = read_table(path)
    d = len(names) - 1
    rows = [r for r in rows if len(r) == d + 1]
    X = np.array([[_to_float(v) for v in r[:d]] for r in rows], dtype=np.float64)
    y = np.array([_label_to_int(r[d]) for r in rows], dtype=np.int64)

    if dedup:
        X, y = _deduplicate(X, y)
    return X, y, list(names[:d])


def _is_numeric(values) -> bool:
    for v in values:
        try:
            _to_float(v)
        except ValueError:
            return False
    return True


def find_label_column(names, label_column=None):
    """Index of the label column: the one named, else a usual label name, else the last."""
    low = [n.strip().lower() for n in names]
    if label_column:
        if label_column.lower() not in low:
            raise ValueError(f"label column {label_column!r} not found; columns: {names}")
        return low.index(label_column.lower())
    for g in _LABEL_GUESSES:
        if g in low:
            return low.index(g)
    return len(names) - 1


def load_dataset(path: str, label_column: str = None, dedup: bool = False):
    """Load a labelled training table (.arff or .csv).

    The label is ``label_column``, else a column called defective/bug/label/...,
    else the last column. Non-metric columns (module, file, start_line, ...; see
    META_COLUMNS) and non-numeric columns are dropped.

    Returns X (n, d) float64, y (n,) int64, feature_names, label_name.
    """
    names, rows = read_table(path)
    names = [n.strip() for n in names]
    rows = [r for r in rows if len(r) == len(names)]
    if not rows:
        raise ValueError(f"{path}: no data rows")
    li = find_label_column(names, label_column)
    feats = [j for j, n in enumerate(names) if j != li and n.lower() not in META_COLUMNS
             and _is_numeric(r[j] for r in rows)]
    dropped = [names[j] for j in range(len(names)) if j != li and j not in feats]
    if dropped:
        from utils.logger import get_logger

        get_logger("afs_gan").info(f"  not used as features: {dropped}")
    X = np.array([[_to_float(r[j]) for j in feats] for r in rows], dtype=np.float64)
    y = np.array([_label_to_int(r[li]) for r in rows], dtype=np.int64)
    if dedup:
        X, y = _deduplicate(X, y)
    return X, y, [names[j] for j in feats], names[li]


def _deduplicate(X, y):
    keys = [tuple(np.nan_to_num(r, nan=-1e18)) for r in X]
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    keep = []
    for idx in groups.values():
        labels = set(y[idx].tolist())
        if len(labels) == 1:
            keep.append(idx[0])
    keep = np.array(sorted(keep))
    return X[keep], y[keep]


def make_synthetic(n: int = 500, d: int = 21, defect_rate: float = 0.15, seed: int = 42):
    """Heavy-tailed, imbalanced synthetic data resembling static code metrics."""
    rng = np.random.default_rng(seed)
    n_pos = max(2, int(round(n * defect_rate)))
    y = np.zeros(n, dtype=np.int64)
    y[:n_pos] = 1
    rng.shuffle(y)
    latent = rng.normal(size=(n, 3)) + y[:, None] * np.array([1.2, 0.8, 0.5])
    W = rng.normal(size=(3, d))
    X = np.exp(0.6 * (latent @ W) / np.sqrt(3) + rng.normal(scale=0.4, size=(n, d)))
    X = np.round(X * 10, 1)
    names = [f"metric_{j}" for j in range(d)]
    return X, y, names
