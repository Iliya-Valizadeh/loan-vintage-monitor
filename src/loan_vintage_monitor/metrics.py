"""Metrics: ROC-AUC with a paired bootstrap, Brier score, ECE and the approved bad rate."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import config as C

Array = npt.NDArray[np.float64]


def auc(y: Array, p: Array) -> float:
    return float(roc_auc_score(y, p))


def brier(y: Array, p: Array) -> float:
    """Mean squared gap between predicted default rate and the 0/1 outcome."""
    return float(brier_score_loss(y, p))


def ece(y: Array, p: Array, n_bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p, kind="mergesort")
    total = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            total += len(idx) * abs(float(p[idx].mean()) - float(y[idx].mean()))
    return total / len(p)


def bootstrap_auc(
    y: Array,
    scores: dict[str, Array],
    n_boot: int = C.N_BOOT,
    seed: int = C.SEED,
    diff: tuple[str, str] | None = None,
) -> dict[str, dict[str, float]]:
    """95% percentile intervals for ROC-AUC from resampling test rows with replacement.

    Every model is scored on the same resampled rows, so `diff=(a, b)` gives a paired
    interval for AUC(a) - AUC(b).
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    draws: dict[str, list[float]] = {name: [] for name in scores}
    if diff:
        draws["diff"] = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yi = y[i]
        if yi.sum() in (0, len(yi)):
            continue
        vals = {name: auc(yi, s[i]) for name, s in scores.items()}
        for name, v in vals.items():
            draws[name].append(v)
        if diff:
            draws["diff"].append(vals[diff[0]] - vals[diff[1]])
    out: dict[str, dict[str, float]] = {}
    for name, d in draws.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[name] = {"lo": float(lo), "hi": float(hi)}
    return out


def approved_bad_rate(y: Array, p: Array, threshold: float) -> dict[str, Any]:
    """Default rate among applicants a lender would approve (score below the threshold)."""
    approved = p < threshold
    return {
        "declined_share": float(1 - approved.mean()),
        "approved_share": float(approved.mean()),
        "bad_rate_approved": float(y[approved].mean()),
        "bad_rate_declined": float(y[~approved].mean()) if (~approved).any() else float("nan"),
    }
