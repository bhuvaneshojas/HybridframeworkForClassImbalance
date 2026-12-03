#!/usr/bin/env python3
"""train.py — train the final AFS-GAN + BiLSTM-Transformer + Meta-Learner model on a
whole labelled dataset and save it as one bundle for predict.py.

Usage
-----
python train.py --dataset KC1 --data_path data/raw/kc1.arff
python train.py --dataset KC1 --model_out saved_models/kc1.afsgan.zip --device cuda
python train.py --dataset MYPROJ --data_path data/myproj_train.csv     # from mine_git.py

Every hyperparameter flag of run_experiment.py works here too (same config file).
The model's expected performance on unseen modules is the cross-validated estimate
from run_experiment.py; if results/<DATASET>/results.json exists it is stored in
the bundle and shown by predict.py.
"""

import os
import sys
import json
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_experiment  # noqa: E402
from data.loader import load_dataset, make_synthetic  # noqa: E402
from models.predictor import HybridDefectPredictor  # noqa: E402
from utils.config import set_seed  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger("afs_gan")


def parse_args(argv=None):
    p = run_experiment.build_parser()
    p.description = "Train and save the final AFS-GAN + BiLSTM-T + Meta-Learner model"
    p.add_argument("--model_out", default=None, help="default: saved_models/<dataset>.afsgan.zip")
    p.add_argument("--results_dir", default="results",
                   help="where run_experiment.py wrote its CV results (to embed in the bundle)")
    args = run_experiment.parse_args(argv, parser=p)
    if args.model_out is None:
        args.model_out = os.path.join("saved_models", f"{args.dataset.lower()}.afsgan.zip")
    return args


def _cv_estimate(results_dir, dataset):
    f = os.path.join(results_dir, dataset, "results.json")
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as fh:
        r = json.load(fh)
    ours = r["summary"]["ours"]
    return {"source": f, "finished": r.get("finished"),
            "threshold_metric": r["config"].get("threshold_metric"),
            **{k: round(ours[k]["mean"], 4) for k in
               ["accuracy", "precision", "recall", "f1", "auc", "mcc", "fpr", "fnr"]}}


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    t0 = time.time()

    if args.synthetic:
        X, y, names = make_synthetic(n=500, d=21, seed=args.seed)
        label_name, source = "defective", "synthetic"
    else:
        X, y, names, label_name = load_dataset(args.data_path, args.label_column, dedup=args.dedup)
        source = args.data_path
    logger.info(f"Training on {args.dataset}: n={len(X)}, d={len(names)}, "
                f"defect rate={100 * y.mean():.1f}% | device={args.device}")

    model = HybridDefectPredictor(args).fit(X, y, names)

    cv = _cv_estimate(args.results_dir, args.dataset)
    os.makedirs(os.path.dirname(os.path.abspath(args.model_out)), exist_ok=True)
    model.save(args.model_out, extra={
        "dataset": args.dataset, "data_source": source, "label_name": label_name,
        "cv_estimate": cv,
    })

    info = model.info_
    print(f"\nSaved model -> {args.model_out}  ({time.time() - t0:.0f}s)")
    print(f"  trained on      : {info['n_modules']} modules, {info['n_defective']} defective")
    print(f"  features used   : {info['k_star']} of {len(names)} (AFS-SHAP)")
    print(f"  meta weights    : " + ", ".join(f"{k} {v:+.2f}" for k, v in info["meta_weights"].items()))
    op = model.operating_point(model.threshold_)
    print(f"  threshold       : {info['threshold']:.3f} ({info['threshold_metric']}-optimal) -> "
          f"expected to catch {100 * op['recall']:.0f}% of defective modules, "
          f"{100 * op['precision']:.0f}% of flagged ones really defective")
    if model.threshold_metric_ == "accuracy":
        f1op = model.operating_point(model.thresholds_["f1"])
        print(f"  WARNING         : accuracy mode maximises accuracy by flagging few modules; it "
              f"misses {100 * (1 - op['recall']):.0f}% of defective modules. For finding defects "
              f"use --threshold_metric f1 (catches ~{100 * f1op['recall']:.0f}%) or "
              f"predict.py --target_recall 0.8.")
    if cv:
        print(f"  expected (10-fold CV): accuracy {cv['accuracy']:.3f}, F1 {cv['f1']:.3f}, "
              f"AUC {cv['auc']:.3f}, MCC {cv['mcc']:.3f}")
    else:
        print(f"  no CV estimate found in {args.results_dir}/{args.dataset}/ — run "
              f"run_experiment.py to measure expected performance")
    return model


if __name__ == "__main__":
    main()
