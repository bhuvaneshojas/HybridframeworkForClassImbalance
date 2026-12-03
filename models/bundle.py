"""Safe model bundles — no pickle anywhere.

A bundle (``*.afsgan.zip``) is a plain zip archive:

    manifest.json   configuration, feature names, thresholds, meta-learner weights,
                    training info, and a SHA-256 of every other member
    arrays.npz      every numeric array (preprocessor statistics, network weights,
                    random-forest trees, calibration data) — read with
                    ``allow_pickle=False``
    xgb.json        the XGBoost model in XGBoost's own JSON format
    rf.json         only if the RF fell back to XGBoost's RF mode

Loading therefore never executes code from the file (unlike ``torch.load`` /
``pickle``), and a corrupted or edited member is detected by its checksum.

The random forest is stored as its raw tree arrays and evaluated with NumPy
(``TreeForest``) — the same arithmetic as scikit-learn's predict_proba.
"""

import io
import json
import hashlib
import zipfile

import numpy as np

FORMAT = "afsgan-bundle"
BUNDLE_VERSION = 2


# ─────────────────────────────────────────────────────────────────────────────
# Portable model pieces
# ─────────────────────────────────────────────────────────────────────────────

class TreeForest:
    """A scikit-learn RandomForestClassifier reduced to arrays.

    All trees are concatenated; ``roots`` holds each tree's root node index.
    Leaf probabilities are the normalised class values, so predict_proba equals
    scikit-learn's (mean over trees of each tree's leaf class distribution).
    """

    def __init__(self, left, right, feature, threshold, proba, roots):
        self.left, self.right = left, right
        self.feature, self.threshold = feature, threshold
        self.proba, self.roots = proba, roots

    @classmethod
    def from_sklearn(cls, rf):
        L, R, F, T, P, roots = [], [], [], [], [], []
        off = 0
        for est in rf.estimators_:
            t = est.tree_
            v = t.value[:, 0, :].astype(np.float64)
            v = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-300)
            leaf = t.children_left == -1
            L.append(np.where(leaf, -1, t.children_left + off))
            R.append(np.where(leaf, -1, t.children_right + off))
            F.append(np.where(leaf, 0, t.feature))
            T.append(t.threshold)
            P.append(v[:, 1])
            roots.append(off)
            off += t.node_count
        cat = np.concatenate
        return cls(cat(L).astype(np.int32), cat(R).astype(np.int32), cat(F).astype(np.int32),
                   cat(T).astype(np.float64), cat(P).astype(np.float64),
                   np.array(roots, dtype=np.int64))

    def to_arrays(self, prefix):
        return {f"{prefix}.{k}": getattr(self, k)
                for k in ["left", "right", "feature", "threshold", "proba", "roots"]}

    @classmethod
    def from_arrays(cls, arrs, prefix):
        return cls(*[arrs[f"{prefix}.{k}"] for k in
                     ["left", "right", "feature", "threshold", "proba", "roots"]])

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        node = np.broadcast_to(self.roots, (n, len(self.roots))).copy()
        rows = np.arange(n)[:, None]
        while True:
            internal = self.left[node] != -1
            if not internal.any():
                break
            go_left = X[rows, self.feature[node]] <= self.threshold[node]
            nxt = np.where(go_left, self.left[node], self.right[node])
            node = np.where(internal, nxt, node)
        p1 = self.proba[node].mean(axis=1)
        return np.column_stack([1 - p1, p1])


class XGBModel:
    """An XGBoost booster loaded from its JSON, with a predict_proba like the
    scikit-learn wrapper's."""

    def __init__(self, raw_json: bytes):
        import xgboost as xgb

        self.raw = bytes(raw_json)
        self.booster = xgb.Booster()
        self.booster.load_model(bytearray(self.raw))

    @classmethod
    def from_sklearn(cls, model):
        return cls(model.get_booster().save_raw("json"))

    def predict_proba(self, X):
        import xgboost as xgb

        p1 = self.booster.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32)))
        return np.column_stack([1 - p1, p1])


def _logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


class LogisticMeta:
    """The fitted logistic meta-learner of StackedEnsemble, as plain numbers."""

    def __init__(self, coef, intercept, learner_names):
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.learner_names = list(learner_names)
        self.weights_ = dict(zip(self.learner_names, self.coef.tolist()))
        self.intercept_ = self.intercept

    def predict_proba(self, P):
        z = _logit(P) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))


def _portable_forest(model):
    """sklearn RF -> TreeForest; XGBoost RF fallback -> XGBModel."""
    if hasattr(model, "estimators_"):
        return TreeForest.from_sklearn(model)
    return XGBModel.from_sklearn(model)


# ─────────────────────────────────────────────────────────────────────────────
# Save / load
# ─────────────────────────────────────────────────────────────────────────────

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_bundle(model, path, extra=None, arch_keys=()):
    """Write a fitted HybridDefectPredictor to ``path`` (zip, no pickle)."""
    a = model.args
    prep, sel = model.prep_, model.selector_
    arrays = {
        "prep.medians": prep.medians_, "prep.lo": prep.lo_, "prep.hi": prep.hi_,
        "prep.mean": prep.mean_, "prep.std": prep.std_, "prep.kept": prep.kept_,
        "sel.selected_indices": np.asarray(sel.selected_indices_, dtype=np.int64),
        "sel.rho": sel.rho_, "sel.mi": sel.mi_scores_, "sel.shap": sel.shap_scores_,
        "calib.meta_oof": np.asarray(model.meta_oof_, dtype=np.float64),
        "calib.y": np.asarray(model.calib_y_, dtype=np.int8),
    }
    for i, net in enumerate(model.deep_models_):
        for k, v in net.state_dict().items():
            arrays[f"deep{i}.{k}"] = v.detach().cpu().numpy()

    members = {}
    fallbacks = []
    for i, fb in enumerate(model.deep_fallbacks_):
        p = _portable_forest(fb)
        if isinstance(p, TreeForest):
            arrays.update(p.to_arrays(f"fallback{i}"))
            fallbacks.append("forest")
        else:
            members[f"fallback{i}.json"] = p.raw
            fallbacks.append("xgb")
    rf = _portable_forest(model.rf_)
    if isinstance(rf, TreeForest):
        arrays.update(rf.to_arrays("rf"))
        rf_kind = "forest"
    else:
        members["rf.json"] = rf.raw
        rf_kind = "xgb"
    members["xgb.json"] = XGBModel.from_sklearn(model.xgb_).raw

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    members["arrays.npz"] = buf.getvalue()

    ens = model.ensemble_
    coef = ens.meta_.coef_[0] if hasattr(ens, "meta_") else ens.coef
    manifest = {
        "format": FORMAT,
        "bundle_version": BUNDLE_VERSION,
        "arch": {k: getattr(a, k) for k in arch_keys},
        "K": int(model.K_),
        "feature_names_in": list(model.feature_names_in_),
        "preprocessor": {"iqr_k": prep.iqr_k, "log_transform": prep.log_transform,
                         "eps": prep.eps, "feature_names_out": list(prep.feature_names_out_)},
        "selector": {"selected_names": list(sel.selected_names_),
                     "feature_names": list(sel.feature_names_), "k_star": int(sel.k_star_),
                     "alpha": sel.alpha},
        "n_deep": len(model.deep_models_),
        "fallbacks": fallbacks,
        "rf_kind": rf_kind,
        "meta": {"coef": [float(c) for c in coef], "intercept": float(ens.intercept_),
                 "learner_names": list(ens.learner_names)},
        "threshold": float(model.threshold_),
        "thresholds": {k: float(v) for k, v in model.thresholds_.items()},
        "threshold_metric": model.threshold_metric_,
        "info": {**model.info_, **(extra or {})},
        "train_config": {k: v for k, v in vars(a).items()
                         if isinstance(v, (int, float, str, bool, type(None)))},
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in members.items()},
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps(_jsonable(manifest), indent=1))
        for name, data in members.items():
            z.writestr(name, data)
    return path


def read_manifest(path):
    """Only the manifest (cheap) — used to list models without loading them."""
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json"))


def load_bundle(path, device="cpu"):
    """Rebuild a HybridDefectPredictor from a bundle written by save_bundle."""
    from types import SimpleNamespace

    from data.preprocessing import Preprocessor
    from data.afs_shap import AFSSHAPSelector
    from models.predictor import HybridDefectPredictor, _build_net
    import torch

    if not zipfile.is_zipfile(path):
        raise ValueError(
            f"{path} is not a safe model bundle (zip). Old pickle bundles (*.pt) are no "
            f"longer loaded because a pickle can run code; retrain with train.py.")
    with zipfile.ZipFile(path) as z:
        man = json.loads(z.read("manifest.json"))
        if man.get("format") != FORMAT or man.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(f"{path}: unsupported bundle (format={man.get('format')}, "
                             f"version={man.get('bundle_version')})")
        blobs = {}
        for name, digest in man["sha256"].items():
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{path}: member {name} is corrupted or was modified")
            blobs[name] = data
    with np.load(io.BytesIO(blobs["arrays.npz"]), allow_pickle=False) as npz:
        A = {k: npz[k] for k in npz.files}

    m = HybridDefectPredictor(SimpleNamespace(**man["train_config"]))
    m.device = device
    m.K_ = man["K"]
    m.feature_names_in_ = man["feature_names_in"]

    pc = man["preprocessor"]
    prep = Preprocessor(iqr_k=pc["iqr_k"], log_transform=pc["log_transform"], eps=pc["eps"])
    prep.medians_, prep.lo_, prep.hi_ = A["prep.medians"], A["prep.lo"], A["prep.hi"]
    prep.mean_, prep.std_, prep.kept_ = A["prep.mean"], A["prep.std"], A["prep.kept"]
    prep.feature_names_out_ = pc["feature_names_out"]
    m.prep_ = prep

    sc = man["selector"]
    sel = AFSSHAPSelector(alpha=sc["alpha"])
    sel.selected_indices_ = A["sel.selected_indices"]
    sel.selected_names_ = sc["selected_names"]
    sel.feature_names_ = sc["feature_names"]
    sel.k_star_ = sc["k_star"]
    sel.rho_, sel.mi_scores_, sel.shap_scores_ = A["sel.rho"], A["sel.mi"], A["sel.shap"]
    m.selector_ = sel

    m.deep_models_ = []
    for i in range(man["n_deep"]):
        net = _build_net(m.K_, man["arch"])
        pre = f"deep{i}."
        state = {k[len(pre):]: torch.from_numpy(np.array(v)) for k, v in A.items()
                 if k.startswith(pre)}
        net.load_state_dict(state)
        m.deep_models_.append(net.to(device).eval())
    m.deep_fallbacks_ = [TreeForest.from_arrays(A, f"fallback{i}") if kind == "forest"
                         else XGBModel(blobs[f"fallback{i}.json"])
                         for i, kind in enumerate(man["fallbacks"])]
    m.rf_ = (TreeForest.from_arrays(A, "rf") if man["rf_kind"] == "forest"
             else XGBModel(blobs["rf.json"]))
    m.xgb_ = XGBModel(blobs["xgb.json"])
    mc = man["meta"]
    m.ensemble_ = LogisticMeta(mc["coef"], mc["intercept"], mc["learner_names"])
    m.threshold_ = man["threshold"]
    m.thresholds_ = man["thresholds"]
    m.threshold_metric_ = man["threshold_metric"]
    m.info_ = man["info"]
    m.meta_oof_ = A["calib.meta_oof"]
    m.calib_y_ = A["calib.y"].astype(np.int64)
    return m
