"""Console logging + JSON experiment logger."""

import os
import sys
import json
import time
import logging
import numpy as np


def _utf8_console():
    # Windows consoles default to cp1252; avoid UnicodeEncodeError in logs.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def get_logger(name: str = "afs_gan", level: int = logging.INFO) -> logging.Logger:
    _utf8_console()
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


class ExperimentLogger:
    """Collects config, per-fold metrics and a summary; writes results.json."""

    def __init__(self, out_dir: str, dataset: str):
        self.out_dir = out_dir
        self.dataset = dataset
        os.makedirs(out_dir, exist_ok=True)
        self.record = {
            "dataset": dataset,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": {},
            "folds": [],
            "summary": {},
        }

    def log_config(self, cfg: dict):
        self.record["config"] = _to_jsonable(cfg)

    def log_fold(self, fold_idx: int, metrics: dict):
        self.record["folds"].append({"fold": fold_idx, **_to_jsonable(metrics)})

    def log_summary(self, key: str, value):
        self.record["summary"][key] = _to_jsonable(value)

    def save(self, filename: str = "results.json") -> dict:
        self.record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        path = os.path.join(self.out_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.record, f, indent=2)
        return self.record
