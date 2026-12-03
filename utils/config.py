"""YAML config loading and runtime helpers."""

import os
import random
import numpy as np


def load_yaml(path: str) -> dict:
    """Load a YAML file and flatten one level of sections into a single dict.

    ``{"gan": {"latent_dim": 64}}`` becomes ``{"latent_dim": 64}`` so the
    keys line up with the argparse flag names in run_experiment.py.
    """
    import yaml

    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    flat = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            flat.update(v)
        else:
            flat[k] = v
    return flat


def resolve_device(device: str) -> str:
    import torch

    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def set_seed(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
