"""Tests for the end-product pieces: metrics extractor, git labelling, safe model
bundles, cut-off choices, CSV training data and the web app API."""

import os
import sys
import json
import shutil
import zipfile
import subprocess
import urllib.request

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codemetrics import extract_source, extract_paths, write_csv, is_test_path  # noqa: E402
from codemetrics.common import METRIC_COLUMNS  # noqa: E402

TINY = ["--meta_cv_folds", "2", "--gan_steps", "10", "--max_epochs", "2", "--afs_trees", "10",
        "--xgb_trees", "20", "--rf_trees", "20", "--device", "cpu"]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    import train

    d = tmp_path_factory.mktemp("model")
    bundle = d / "syn.afsgan.zip"
    model = train.main(["--dataset", "SYN", "--synthetic", *TINY, "--model_out", str(bundle),
                        "--results_dir", str(d)])
    return model, bundle


# ── metrics extractor ────────────────────────────────────────────────────────

C_SRC = """
static int hits = 0;
/* adds */
int add(int a, int b) { return a + b; }

int grade(int x)
{
    // comment only

    if (x > 90 && x <= 100) {   /* A */
        hits++;
        return 4;
    }
    switch (x / 10) { case 8: return 3; case 7: return 2; default: break; }
    for (int i = 0; i < x; i++) { log_it(i); }
    return x > 50 ? 1 : 0;
}
"""


def test_c_metrics_follow_nasa_definitions():
    rows = {r["function"]: r for r in extract_source(C_SRC, "src/g.c")}
    assert set(rows) == {"add", "grade"}
    g = rows["grade"]
    # v(G) = 1 + if + for + ?: + && + 2 cases
    assert g["CYCLOMATIC_COMPLEXITY"] == 7
    assert g["BRANCH_COUNT"] == 2 * 7 - 1
    assert g["DECISION_COUNT"] == 2 * 3 and g["MULTIPLE_CONDITION_COUNT"] == 2 * 3 + 1
    assert g["CONDITION_COUNT"] == 2 * g["MULTIPLE_CONDITION_COUNT"]
    assert g["CALL_PAIRS"] == 1 and g["PARAMETER_COUNT"] == 1
    assert g["GLOBAL_DATA_COMPLEXITY"] >= 1          # uses the global `hits`
    assert 1 < g["ESSENTIAL_COMPLEXITY"] <= 7         # early returns are unstructured
    assert g["LOC_COMMENTS"] == 1 and g["LOC_BLANK"] == 1 and g["LOC_CODE_AND_COMMENT"] == 1
    assert g["LOC_TOTAL"] == g["LOC_EXECUTABLE"] + g["LOC_CODE_AND_COMMENT"]
    assert g["NUMBER_OF_LINES"] == 12
    a = rows["add"]
    assert a["CYCLOMATIC_COMPLEXITY"] == 1 and a["ESSENTIAL_COMPLEXITY"] == 1
    assert a["PARAMETER_COUNT"] == 2 and a["GLOBAL_DATA_COMPLEXITY"] == 0
    # Halstead identities
    assert a["HALSTEAD_LENGTH"] == a["NUM_OPERATORS"] + a["NUM_OPERANDS"]
    assert abs(a["HALSTEAD_EFFORT"] - a["HALSTEAD_DIFFICULTY"] * a["HALSTEAD_VOLUME"]) < 0.01
    span = extract_source(C_SRC, "g.c", loc_total="span")
    assert {r["function"]: r["LOC_TOTAL"] for r in span}["grade"] == 12


def test_other_languages():
    java = """class A { @Get(value = "/x") public int f(List<? extends T> xs) {
        for (T t : xs) { if (t == null) continue; } return xs.size() > 0 ? 1 : 0; } }"""
    js = """export function load(url, opts = {}) { if (!url) throw new Error('x'); return fetch(url); }
const h = async (req) => { return req.a || req.b; };
class S { run() { return 1; } }"""
    go = """func (s *S) Do(x int) (int, error) { if x > 0 { return x, nil }; return 0, nil }"""
    py = '''
def f(a, b=2):
    """doc"""
    if a and b:
        return [x for x in range(a) if x]
    return None

class K:
    def m(self, x):
        try:
            return 1 / x
        except ZeroDivisionError:
            return 0
'''
    j = extract_source(java, "A.java")
    assert [r["function"] for r in j] == ["A.f"] and j[0]["CYCLOMATIC_COMPLEXITY"] == 4
    names = [r["function"] for r in extract_source(js, "a.js")]
    assert names == ["load", "h", "S.run"]
    g = extract_source(go, "a.go")
    assert g[0]["function"] == "Do" and g[0]["CYCLOMATIC_COMPLEXITY"] == 2
    p = {r["function"]: r for r in extract_source(py, "a.py")}
    assert p["f"]["CYCLOMATIC_COMPLEXITY"] == 1 + 1 + 1 + 2  # if, and, comprehension for+if
    assert p["f"]["PARAMETER_COUNT"] == 2 and p["K.m"]["PARAMETER_COUNT"] == 1
    assert p["f"]["LOC_COMMENTS"] == 1                       # the docstring
    assert p["K.m"]["CYCLOMATIC_COMPLEXITY"] == 2            # except handler


def test_extract_paths_skips_tests_and_writes_all_columns(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "src" / "a.c").write_text(C_SRC)
    (tmp_path / "tests" / "test_a.py").write_text("def test_x():\n    assert 1\n")
    (tmp_path / "node_modules" / "x.js").write_text("function f(){}")
    rows = extract_paths([str(tmp_path)])
    assert {r["file"] for r in rows} == {"src/a.c"}
    assert is_test_path("pkg/tests/x.py") and is_test_path("FooTest.java") and not is_test_path("src/a.c")
    out = write_csv(rows, str(tmp_path / "m.csv"))
    head = open(out).readline().strip().split(",")
    assert head[:2] == ["module", "file"] and head[-len(METRIC_COLUMNS):] == METRIC_COLUMNS


# ── git labelling ────────────────────────────────────────────────────────────

def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_mine_git_labels_functions_changed_by_fixes(tmp_path):
    import mine_git
    from data.loader import load_dataset

    repo = tmp_path / "proj"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    src = repo / "lib.py"
    funcs = [f"def f{i}(x):\n    if x > {i}:\n        return x\n    return {i}\n\n" for i in range(12)]
    src.write_text("".join(funcs))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    _git(repo, "tag", "v1")
    # a bug fix touching f3 and f7, and a non-fix touching f5
    text = src.read_text().replace("if x > 3:", "if x >= 3:").replace("return 7\n", "return -7\n")
    src.write_text(text)
    _git(repo, "commit", "-q", "-am", "Fix off-by-one in f3 and wrong default in f7")
    src.write_text(src.read_text().replace("return 5\n", "return 5  # tidy\n"))
    _git(repo, "commit", "-q", "-am", "Refactor f5 (#12)")

    out = tmp_path / "train.csv"
    mine_git.main(["--repo", str(repo), "--releases", "v1", "--until", "HEAD", "--out", str(out)])
    rows = {r.split(",")[0]: r for r in out.read_text().splitlines()[1:]}
    labels = {k.split("::")[1]: v.rsplit(",", 1)[1] for k, v in rows.items()}
    assert {k for k, v in labels.items() if v == "Y"} == {"f3", "f7"}
    X, y, names, label = load_dataset(str(out))
    assert label == "defective" and y.sum() == 2 and len(X) == 12
    assert "start_line" not in names and "fix_commits" not in names and "CYCLOMATIC_COMPLEXITY" in names


# ── safe bundles + cut-offs ──────────────────────────────────────────────────

def test_bundle_has_no_pickle_and_detects_tampering(tiny_model, tmp_path):
    from models.predictor import HybridDefectPredictor

    _, bundle = tiny_model
    with zipfile.ZipFile(bundle) as z:
        names = set(z.namelist())
        assert {"manifest.json", "arrays.npz", "xgb.json"} <= names
        assert not any(n.endswith((".pkl", ".pt", ".pickle")) for n in names)
        with np.load(z.open("arrays.npz"), allow_pickle=False) as npz:  # no object arrays
            assert all(npz[k].dtype != object for k in npz.files)
        man = json.loads(z.read("manifest.json"))
    bad = tmp_path / "bad.afsgan.zip"
    with zipfile.ZipFile(bundle) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in zin.namelist():
            data = zin.read(n)
            zout.writestr(n, data + b" " if n == "xgb.json" else data)
    with pytest.raises(ValueError, match="corrupted or was modified"):
        HybridDefectPredictor.load(str(bad))
    old = tmp_path / "old.pt"
    old.write_bytes(b"\x80\x04not a zip")
    with pytest.raises(ValueError, match="not a safe model bundle"):
        HybridDefectPredictor.load(str(old))
    assert man["bundle_version"] == 2


def test_cutoff_modes(tiny_model, tmp_path):
    import predict
    from data.loader import make_synthetic

    model, bundle = tiny_model
    t80 = model.threshold_for(0.8)
    assert model.operating_point(t80)["recall"] >= 0.8
    assert model.threshold_for(0.95) <= t80 <= model.threshold_for(0.5)

    X, y, names = make_synthetic(n=60, d=21, seed=7)
    csv_in = tmp_path / "in.csv"
    with open(csv_in, "w") as fh:
        fh.write(",".join(["module"] + names) + "\n")
        for i, row in enumerate(X):
            fh.write(",".join([f"m{i}"] + [str(v) for v in row]) + "\n")
    probs = predict.main(["--model", str(bundle), "--input", str(csv_in), "--flag_top", "10",
                          "--top", "0", "--device", "cpu"])
    out = (tmp_path / "in_predictions.csv").read_text().splitlines()[1:]
    assert sum(line.split(",")[2] == "defective" for line in out) == 6  # 10% of 60
    assert out[0].startswith("m")  # 'module' column picked up automatically
    predict.main(["--model", str(bundle), "--input", str(csv_in), "--target_recall", "0.8",
                  "--top", "0", "--device", "cpu"])
    tpl = tmp_path / "tpl.csv"
    predict.main(["--model", str(bundle), "--template", str(tpl)])
    assert tpl.read_text().strip().split(",") == ["module"] + names
    assert len(probs) == 60


def test_train_from_csv_with_metadata_columns(tmp_path):
    from data.loader import load_dataset, make_synthetic

    X, y, names = make_synthetic(n=50, d=5, seed=3)
    p = tmp_path / "t.csv"
    with open(p, "w") as fh:
        fh.write("module,file,start_line," + ",".join(names) + ",bug\n")
        for i, (row, lab) in enumerate(zip(X, y)):
            fh.write(f"m{i},a.c,{i}," + ",".join(map(str, row)) + f",{int(lab)}\n")
    X2, y2, n2, label = load_dataset(str(p))
    assert n2 == names and label == "bug" and np.array_equal(y, y2) and np.allclose(X, X2)


# ── web app ──────────────────────────────────────────────────────────────────

def test_app_api(tiny_model, tmp_path):
    import threading
    import app

    _, bundle = tiny_model
    srv = app.make_server(port=0, models_dir=str(os.path.dirname(bundle)))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def call(path, body=None, token=app.TOKEN):
        req = urllib.request.Request(base + path, data=None if body is None else
                                     json.dumps(body).encode(), headers={"X-Token": token})
        with urllib.request.urlopen(req) as r:
            return r.read()

    try:
        page = call("/").decode()
        assert app.TOKEN in page and "Defect Predictor" in page
        with pytest.raises(urllib.error.HTTPError):  # API refuses calls without the token
            call("/api/models", token="wrong")
        models = json.loads(call("/api/models"))["models"]
        assert [m["file"] for m in models] == ["syn.afsgan.zip"]
        src = tmp_path / "code"
        src.mkdir()
        (src / "a.c").write_text(C_SRC)
        res = json.loads(call("/api/predict", {"model": "syn.afsgan.zip", "path": str(src),
                                               "allow_missing": True}))
        assert len(res["modules"]) == 2 and 0 <= res["modules"][0]["p"] <= 1
        assert len(res["calibration"]["p"]) == len(res["calibration"]["y"]) > 0
    finally:
        srv.shutdown()


# ── evaluation metrics ───────────────────────────────────────────────────────

def test_metrics_match_sklearn_and_pooling():
    from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score,
                                 recall_score, roc_auc_score, brier_score_loss)
    from evaluation.metrics import compute_metrics, metrics_from_predictions, aggregate_folds

    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.2).astype(int)
    p = np.clip(0.35 * y + 0.65 * rng.random(400), 0, 1)
    m = compute_metrics(y, p, 0.45)
    yp = (p >= 0.45).astype(int)
    ref = {"accuracy": accuracy_score(y, yp), "precision": precision_score(y, yp),
           "recall": recall_score(y, yp), "f1": f1_score(y, yp), "mcc": matthews_corrcoef(y, yp),
           "auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p)}
    assert all(abs(m[k] - v) < 1e-12 for k, v in ref.items())
    # pooling two "folds" with different thresholds = metrics of the summed confusion matrix
    a, b = slice(0, 200), slice(200, 400)
    pred = np.concatenate([(p[a] >= 0.3), (p[b] >= 0.6)]).astype(int)
    pooled = metrics_from_predictions(y, p, pred)
    assert pooled["tp"] == compute_metrics(y[a], p[a], 0.3)["tp"] + compute_metrics(y[b], p[b], 0.6)["tp"]
    assert abs(pooled["f1"] - f1_score(y, pred)) < 1e-12
    agg = aggregate_folds([compute_metrics(y[a], p[a], 0.3), compute_metrics(y[b], p[b], 0.6)])
    assert abs(agg["f1"]["std"] - np.std([compute_metrics(y[a], p[a], 0.3)["f1"],
                                          compute_metrics(y[b], p[b], 0.6)["f1"]], ddof=1)) < 1e-12


def test_effort_metrics_bounds_and_baselines():
    from evaluation.metrics import effort_metrics

    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.2).astype(int)
    loc = rng.integers(1, 300, 300).astype(float)
    best = effort_metrics(y, y * 1000 - loc, loc)            # defective first, small first
    worst = effort_metrics(y, -(y * 1000) + loc, loc)        # clean first, large first
    assert abs(best["popt"] - 1) < 1e-12 and abs(worst["popt"]) < 1e-12
    assert best["ifa"] == 0 and best["recall_at_20_effort"] > 0.9
    rand = np.mean([effort_metrics(y, rng.random(300), loc)["popt"] for _ in range(200)])
    assert abs(rand - 0.5) < 0.05
    e = effort_metrics(y, rng.random(300), loc)
    assert 0 <= e["recall_at_20_modules"] <= 1 and 0 <= e["precision_at_20_modules"] <= 1


def test_corrected_ttest_and_bootstrap():
    from scipy.stats import t as t_dist
    from evaluation.metrics import bootstrap_ci, compute_metrics, corrected_ttest

    a, b = np.array([.70, .72, .68, .75, .71]), np.array([.69, .70, .69, .70, .70])
    d = a - b
    t = d.mean() / np.sqrt((1 / 5 + 1 / 4) * d.var(ddof=1))
    r = corrected_ttest(a, b, 1 / 4)
    assert abs(r["t"] - t) < 1e-12 and abs(r["p_value"] - 2 * t_dist.sf(abs(t), 4)) < 1e-12
    rng = np.random.default_rng(3)
    y = (rng.random(300) < 0.3).astype(int)
    p = np.clip(0.3 * y + 0.7 * rng.random(300), 0, 1)
    ci = bootstrap_ci(y, p, (p >= 0.5).astype(int), n_boot=300)
    m = compute_metrics(y, p, 0.5)
    assert all(ci[k][0] <= m[k] <= ci[k][1] for k in ("f1", "auc", "mcc", "accuracy"))


def test_evaluate_script(tiny_model, tmp_path):
    import evaluate
    from data.loader import make_synthetic

    _, bundle = tiny_model
    X, y, names = make_synthetic(n=120, d=21, seed=11)
    p = tmp_path / "test.csv"
    with open(p, "w") as fh:
        fh.write(",".join(["module"] + names + ["LOC_TOTAL", "defective"]) + "\n")
        for i, (row, lab) in enumerate(zip(X, y)):
            fh.write(",".join([f"m{i}"] + [str(v) for v in row] + [str(10 + i), "Y" if lab else "N"]) + "\n")
    rep = evaluate.main(["--model", str(bundle), "--input", str(p), "--out_dir", str(tmp_path / "rep"),
                         "--bootstrap", "100", "--device", "cpu"])
    assert rep["n_modules"] == 120 and 0 <= rep["metrics"]["auc"] <= 1
    assert set(rep["effort_aware"]) >= {"Model (probability)", "Largest modules first"}
    assert len(rep["operating_points"]) == 10
    for f in ["report.md", "report.json", "predictions.csv", "roc.png", "pr_curve.png",
              "effort_curve.png", "calibration.png", "confusion_matrix.png"]:
        assert (tmp_path / "rep" / f).exists(), f


def test_accuracy_tuning_is_nested(tmp_path):
    import tune_accuracy

    res = tune_accuracy.main(["--dataset", "SYN", "--synthetic", "--n_folds", "2", *TINY,
                              "--bootstrap", "0", "--candidates", "default", "no_gan_unweighted",
                              "--tune_dir", str(tmp_path)])
    assert sum(res["selection_counts"].values()) == 2
    for f in res["folds"]:  # the selected config is the one with the best TRAINING score
        assert f["selected"] == max(f["inner_accuracy"], key=f["inner_accuracy"].get)
    assert 0 <= res["pooled"]["accuracy"] <= 1


# ── confident mode + history metrics ─────────────────────────────────────────

def test_confident_mode_meets_target_on_training_data(tiny_model, tmp_path):
    import predict
    from data.loader import make_synthetic
    from evaluation.metrics import select_confident, selective_metrics, selective_cv

    rng = np.random.default_rng(5)
    y = (rng.random(600) < 0.2).astype(int)
    p = np.clip(0.5 * y + 0.5 * rng.random(600), 0, 1)
    lo, hi, cov = select_confident(p, y, 0.95)
    s = selective_metrics(y, p, lo, hi)
    assert s["accuracy_on_decided"] >= 0.95 and abs(s["coverage"] - cov) < 1e-12
    folds = np.arange(600) % 5
    cv = selective_cv(p, y, folds, 0.95)
    assert 0 < cv["coverage"] <= 1 and cv["decided"] == round(cv["coverage"] * 600)

    model, bundle = tiny_model
    X, _, names = make_synthetic(n=80, d=21, seed=9)
    f = tmp_path / "m.csv"
    with open(f, "w") as fh:
        fh.write(",".join(["module"] + names) + "\n")
        for i, row in enumerate(X):
            fh.write(",".join([f"m{i}"] + [str(v) for v in row]) + "\n")
    if model.confident_cutoffs(0.9)[0] is not None:
        predict.main(["--model", str(bundle), "--input", str(f), "--confident", "0.9", "--top", "0",
                      "--device", "cpu"])
        labels = {line.split(",")[2] for line in (tmp_path / "m_predictions.csv").read_text().splitlines()[1:]}
        assert labels <= {"clean", "defective", "uncertain"}


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_history_metrics_use_only_the_past(tmp_path):
    from codemetrics import extract_source
    from codemetrics.history import add_history

    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "a@example.com")
    _git(repo, "config", "user.name", "alice")
    src = repo / "m.py"
    src.write_text("def a(x):\n    return x\n\n\ndef b(x):\n    return x\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    src.write_text(src.read_text().replace("    return x\n\n\ndef b", "    return x + 1\n\n\ndef b"))
    _git(repo, "commit", "-q", "-am", "fix bug in a")
    _git(repo, "-c", "user.name=bob", "commit", "-q", "--allow-empty", "-m", "noop")
    _git(repo, "tag", "R")
    src.write_text(src.read_text().replace("return x\n", "return 2 * x\n"))  # after R: ignored
    _git(repo, "commit", "-q", "-am", "fix b")
    rows = extract_source(subprocess.run(["git", "-C", str(repo), "show", "R:m.py"], capture_output=True,
                                         text=True).stdout, "m.py")
    add_history(str(repo), "R", rows, days=365)
    h = {r["function"]: r for r in rows}
    assert h["a"]["HIST_CHANGES"] == 1 and h["a"]["HIST_PAST_FIXES"] == 1 and h["a"]["HIST_AUTHORS"] == 1
    assert h["b"]["HIST_CHANGES"] == 0 and h["b"]["HIST_CHURN"] == 0   # its fix came after R
    assert h["a"]["HIST_FILE_AGE_DAYS"] >= 0
