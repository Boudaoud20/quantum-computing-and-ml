"""Shared utilities: seeding, result I/O, paired statistics."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # torch is optional for some experiments
        pass


def save_json(obj, name: str) -> Path:
    path = RESULTS / name
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return path


def bootstrap_ci(x, stat=np.mean, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap confidence interval of `stat(x)`."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = stat(x[idx], axis=1)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test on paired samples (returns statistic, p)."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return 0.0, 1.0
    r = wilcoxon(a, b)
    return float(r.statistic), float(r.pvalue)
