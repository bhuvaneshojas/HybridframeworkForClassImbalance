"""Smoke tests — run with:  python -m pytest tests/test_smoke.py -v"""

import os
import sys
import json

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.loader import make_synthetic, load_arff  # noqa: E402
from data.preprocessing import Preprocessor  # noqa: E402
from data.afs_shap import AFSSHAPSelector  # noqa: E402
from data.dcgan import augment_dcgan  # noqa: E402
from data.smote import smote  # noqa: E402
from data.sequencer import SequenceBuilder  # noqa: E402
from models.deep_head import BiLSTMTransformerClassifier  # noqa: E402
from models.meta_learner import StackedEnsemble  # noqa: E402
from evaluation.metrics import compute_metrics, select_threshold, aggregate_folds  # noqa: E402


@pytest.fixture(scope="module")
def data():
    X, y, names = make_synthetic(n=300, d=12, seed=0)
    return X, y, names


def test_loader_arff(tmp_path):
    p = tmp_path / "toy.arff"
    p.write_text(
        "@relation toy\n@attribute a numeric\n@attribute b numeric\n"
        "@attribute Defective {Y,N}\n@data\n1,2,N\n3,?,Y\n5,6,N\n5,6,N\n"
    )
    X, y, names = load_arff(str(p))
    assert X.shape == (4, 2) and names == ["a", "b"]
    assert y.tolist() == [0, 1, 0, 0] and np.isnan(X[1, 1])
    Xd, yd, _ = load_arff(str(p), dedup=True)
    assert len(Xd) == 3


def test_preprocessing_no_nan(data):
    X, y, names = data
    X = X.copy(); X[0, 0] = np.nan
    prep = Preprocessor()
    Z = prep.fit_transform(X, names)
    assert not np.isnan(Z).any()
    assert np.allclose(Z.mean(0), 0, atol=1e-5)
    assert len(prep.feature_names_out_) == Z.shape[1]


def test_afs_shap_selects_ordered_subset(data):
    X, y, names = data
    Z = Preprocessor().fit_transform(X)
    sel = AFSSHAPSelector(k_min=3, n_trees=20, random_state=0)
    Zs = sel.fit_transform(Z, y, names)
    assert 3 <= Zs.shape[1] <= Z.shape[1]
    rho_sel = sel.rho_[sel.selected_indices_]
    assert np.all(np.diff(rho_sel) <= 1e-12)  # descending relevance order


def test_dcgan_balances_classes(data):
    X, y, _ = data
    Z = Preprocessor().fit_transform(X)
    Xa, ya, mask = augment_dcgan(Z, y, steps=20, batch_size=32, ratio=1.0,
                                 seed=0, return_mask=True)
    assert (ya == 1).sum() == (ya == 0).sum()
    assert mask.sum() == len(ya) - len(y)
    assert np.isfinite(Xa).all()


def test_smote_balances(data):
    X, y, _ = data
    Xa, ya = smote(X, y)
    assert (ya == 1).sum() == (ya == 0).sum()


def test_model_forward_and_attention():
    K = 7
    m = BiLSTMTransformerClassifier(input_dim=K, hidden_dim=16, d_model=16, n_heads=4, d_ff=32)
    m.eval()  # attention dropout would perturb the weights in train mode
    S = SequenceBuilder().build(np.random.randn(5, K))
    x = torch.as_tensor(S)
    logits, A = m(x, return_attn=True)
    assert logits.shape == (5,) and A.shape == (5, K, K)
    assert torch.allclose(A.sum(-1), torch.ones(5, K), atol=1e-5)


def test_meta_learner_and_threshold():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    P = np.clip(y[:, None] * 0.4 + rng.random((400, 3)) * 0.6, 0.01, 0.99)
    ens = StackedEnsemble().fit(P, y)
    oof = ens.oof_meta_proba(P, y)
    t = select_threshold(oof, y, "mcc")
    m = compute_metrics(y, ens.predict_proba(P), t)
    assert m["auc"] > 0.8 and 0 < t < 1
    assert ens.pac_bayes_bound(n=400, emp_error=0.1) > 0.1
    agg = aggregate_folds([m, m])
    assert agg["accuracy"]["std"] == 0


def test_load_for_prediction_matches_columns_by_name(tmp_path):
    from data.loader import load_for_prediction

    p = tmp_path / "new.csv"
    p.write_text("name,b,extra,a\nm1,2,9,1\nm2,?,9,3\n")
    X, y, ids, missing = load_for_prediction(str(p), ["a", "b"], label_name="Defective",
                                             id_column="name")
    assert ids == ["m1", "m2"] and y is None and missing == []
    assert X[0].tolist() == [1.0, 2.0] and np.isnan(X[1, 1])
    with pytest.raises(ValueError):
        load_for_prediction(str(p), ["a", "b", "c"])
    X, _, _, missing = load_for_prediction(str(p), ["a", "c"], allow_missing=True)
    assert missing == ["c"] and np.isnan(X[:, 1]).all()


def test_train_save_load_predict(tmp_path):
    import train
    import predict
    from models.predictor import HybridDefectPredictor

    bundle = tmp_path / "syn.afsgan.zip"
    model = train.main([
        "--dataset", "SYN", "--synthetic", "--meta_cv_folds", "2", "--gan_steps", "10",
        "--max_epochs", "2", "--afs_trees", "10", "--xgb_trees", "20", "--rf_trees", "20",
        "--device", "cpu", "--model_out", str(bundle), "--results_dir", str(tmp_path),
    ])
    X, y, names = make_synthetic(n=40, d=21, seed=42)
    loaded = HybridDefectPredictor.load(str(bundle))
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X), atol=1e-6)
    assert set(np.unique(loaded.predict(X))) <= {0, 1}

    csv_in = tmp_path / "modules.csv"
    with open(csv_in, "w") as fh:  # columns reversed + an id column: matched by name
        fh.write(",".join(["module"] + names[::-1] + ["defective"]) + "\n")
        for i, (row, lab) in enumerate(zip(X, y)):
            fh.write(",".join([f"m{i}"] + [str(v) for v in row[::-1]] + ["Y" if lab else "N"]) + "\n")
    probs = predict.main(["--model", str(bundle), "--input", str(csv_in), "--id_column", "module",
                          "--device", "cpu", "--top", "0"])
    assert np.allclose(probs, loaded.predict_proba(X), atol=1e-6)
    out = (tmp_path / "modules_predictions.csv").read_text().splitlines()
    assert out[0].startswith("module,defect_probability,prediction,risk_rank")
    assert len(out) == 41
    first = out[1].split(",")  # sorted by risk: rank 1 = highest probability
    assert first[3] == "1" and first[0] == f"m{int(np.argmax(probs))}"


def test_end_to_end_cli(tmp_path):
    import run_experiment

    summary = run_experiment.main([
        "--dataset", "SYN", "--synthetic", "--n_folds", "2", "--meta_cv_folds", "2",
        "--gan_steps", "10", "--max_epochs", "2", "--afs_trees", "10",
        "--xgb_trees", "20", "--rf_trees", "20", "--device", "cpu",
        "--out_dir", str(tmp_path),
    ])
    assert len(summary["folds"]) == 2
    res = json.loads((tmp_path / "SYN" / "results.json").read_text())
    assert 0.0 <= res["summary"]["ours"]["auc"]["mean"] <= 1.0
    assert "baseline_rf_smote" in res["summary"]
    s = res["summary"]
    assert "AFS-GAN+BiLSTM-T (Ours)" in s["pooled"] and "RF+SMOTE" in s["pooled"]
    assert "f1" in s["corrected_ttest_vs_rf_smote"]
    assert (tmp_path / "SYN" / "oof_predictions.csv").exists()
