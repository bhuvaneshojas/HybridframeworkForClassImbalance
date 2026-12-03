#!/usr/bin/env python3
"""check_setup.py — verify that everything the defect predictor needs is in place.

    python check_setup.py

Checks the Python version, each required package (and that it really imports —
on Windows, Smart App Control can block some compiled libraries), GPU
availability, git, the NASA datasets and the saved models. Prints what to do
about anything missing. Exit code 0 = ready to train and predict.
"""

import os
import sys
import shutil
import importlib
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OK, WARN, FAIL = "ok  ", "warn", "FAIL"
results = []


def report(status, what, detail=""):
    results.append(status)
    print(f"[{status}] {what}" + (f" — {detail}" if detail else ""))


def check_python():
    v = sys.version_info
    if v >= (3, 10):
        report(OK, f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        report(FAIL, f"Python {v.major}.{v.minor}", "Python 3.10 or newer is required")


def check_packages():
    pkgs = [("numpy", "numpy", True), ("scipy", "scipy", True), ("sklearn", "scikit-learn", True),
            ("xgboost", "xgboost", True), ("torch", "torch", True), ("yaml", "pyyaml", True),
            ("matplotlib", "matplotlib", False), ("pytest", "pytest", False)]
    for mod, pip_name, required in pkgs:
        try:
            m = importlib.import_module(mod)
            report(OK, f"{pip_name} {getattr(m, '__version__', '')}")
        except ImportError as e:
            hint = (f"pip install {pip_name}" if "No module" in str(e) else
                    f"installed but cannot load ({e}); on Windows this is usually Smart App "
                    f"Control / Application Control blocking a DLL")
            report(FAIL if required else WARN, f"{pip_name} missing" if "No module" in str(e)
                   else f"{pip_name} blocked", hint + ("" if required else " (only for plots/tests)"))
    # the parts of scikit-learn the pipeline uses
    for mod in ["sklearn.feature_selection", "sklearn.linear_model", "sklearn.model_selection"]:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            report(FAIL, f"{mod} cannot load", str(e))
    try:
        importlib.import_module("sklearn.ensemble")
    except ImportError:
        report(WARN, "sklearn.ensemble blocked", "Random Forest falls back to XGBoost's RF mode")


def check_gpu():
    try:
        import torch

        if torch.cuda.is_available():
            report(OK, f"GPU: {torch.cuda.get_device_name(0)}", "training uses it automatically")
        else:
            report(WARN, "no CUDA GPU", "works on CPU; training is a few times slower")
    except ImportError:
        pass


def check_git():
    if shutil.which("git"):
        out = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip()
        report(OK, out, "needed only by mine_git.py / --rev")
    else:
        report(WARN, "git not found", "install git to label your own history with mine_git.py")


def check_data():
    raw = os.path.join(HERE, "data", "raw")
    have = [f for f in ["cm1", "jm1", "kc1", "pc1", "mc2"] if os.path.exists(os.path.join(raw, f"{f}.arff"))]
    if len(have) == 5:
        report(OK, "NASA datasets: cm1 jm1 kc1 pc1 mc2")
    else:
        report(WARN, f"NASA datasets: {len(have)}/5 present", "python download_datasets.py")


def check_models():
    d = os.path.join(HERE, "saved_models")
    zips = sorted(f for f in os.listdir(d) if f.endswith(".afsgan.zip")) if os.path.isdir(d) else []
    old = sorted(f for f in os.listdir(d) if f.endswith(".pt")) if os.path.isdir(d) else []
    if not zips:
        report(WARN, "no trained models", "python train.py --dataset KC1  (or use the app's Train tab)")
    else:
        from models.bundle import read_manifest

        bad = []
        for f in zips:
            try:
                read_manifest(os.path.join(d, f))
            except Exception as e:
                bad.append(f"{f} ({e})")
        if bad:
            report(FAIL, "unreadable model bundles", "; ".join(bad))
        else:
            report(OK, f"models: {', '.join(zips)}")
    if old:
        report(WARN, f"old pickle models: {', '.join(old)}",
               "no longer loaded (unsafe format); delete them and retrain with train.py")


def check_smoke():
    try:
        from codemetrics import extract_source

        rows = extract_source("int f(int a){ if(a) return 1; return 0; }", "x.c")
        assert rows and rows[0]["CYCLOMATIC_COMPLEXITY"] == 2
        report(OK, "metrics extractor works")
    except Exception as e:
        report(FAIL, "metrics extractor", str(e))


def main():
    print("Defect predictor — setup check\n")
    check_python()
    check_packages()
    check_gpu()
    check_git()
    check_data()
    check_models()
    check_smoke()
    n_fail, n_warn = results.count(FAIL), results.count(WARN)
    print()
    if n_fail:
        print(f"{n_fail} problem(s) to fix (see FAIL lines). Install everything with: "
              f"pip install -r requirements.txt")
    else:
        print("Ready." + (f" ({n_warn} warning(s) — optional extras)" if n_warn else ""))
        print("Start the app:   python app.py")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
