"""WoE-binned logistic regression scorecard (the baseline).

Fit on the train period only. Numeric inputs get up to MAX_BINS quantile bins, then
adjacent bins are pooled until the bad rate is monotone (pool-adjacent-violators, in the
direction that gives the higher IV). Categorical inputs get one bin per level, with rare
levels pooled into OTHER. Missing values get their own bin when there are enough of them.
Inputs with an IV under MIN_IV are dropped. Inputs whose coefficient comes out negative are
then dropped one at a time and the model is refit. Points: BASE_SCORE at BASE_ODDS good:bad
odds, PDO points to double the odds.

WoE is ln(share of bads / share of goods), so a higher WoE means a riskier bin and the
fitted coefficients should be positive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config as C

Array = npt.NDArray[np.float64]

MIN_IV = C.MIN_IV
MAX_BINS = C.MAX_BINS
MIN_BIN_SHARE = C.MIN_BIN_SHARE
MIN_LEVEL_SHARE = C.MIN_LEVEL_SHARE
SMOOTH = 0.5  # added to bad and good counts so no bin has an infinite WoE
PDO = C.PDO
BASE_SCORE = C.BASE_SCORE
BASE_ODDS = C.BASE_ODDS
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def _woe(bad: np.ndarray, good: np.ndarray, total_bad: float, total_good: float) -> np.ndarray:
    return np.log(((bad + SMOOTH) / total_bad) / ((good + SMOOTH) / total_good))


def _iv(bad: Array, good: Array, total_bad: float, total_good: float) -> float:
    w = _woe(bad, good, total_bad, total_good)
    return float(np.sum((bad / total_bad - good / total_good) * w))


def _pav(bad: np.ndarray, tot: np.ndarray, increasing: bool) -> list[list[float]]:
    """Pool adjacent bins until bad rate is monotone. Returns [bad, tot, last_bin] groups."""
    stack: list[list[float]] = []
    for i in range(len(bad)):
        stack.append([float(bad[i]), float(tot[i]), i])
        while len(stack) >= 2:
            r0 = stack[-2][0] / stack[-2][1]
            r1 = stack[-1][0] / stack[-1][1]
            if (r0 > r1) if increasing else (r0 < r1):
                b, t, last = stack.pop()
                stack[-1][0] += b
                stack[-1][1] += t
                stack[-1][2] = last
            else:
                break
    return stack


@dataclass
class FeatureBins:
    name: str
    kind: str  # "numeric" or "categorical"
    labels: list[str]
    woe: np.ndarray
    counts: np.ndarray
    bad_rates: np.ndarray
    iv: float
    edges: np.ndarray = field(default_factory=lambda: np.array([]))
    levels: dict[str, int] = field(default_factory=dict)  # categorical level -> bin
    missing_bin: int = -1
    unseen_bin: int = -1

    def bin_index(self, x: pd.Series) -> np.ndarray:
        if self.kind == "numeric":
            v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
            idx = np.searchsorted(self.edges, v, side="right")
            idx = np.where(np.isnan(v), self.missing_bin, idx)
            return idx.astype(int)
        s = x.astype("object").where(x.notna(), "MISSING").astype(str)
        return s.map(self.levels).fillna(self.unseen_bin).to_numpy(dtype=int)

    def transform(self, x: pd.Series) -> np.ndarray:
        idx = self.bin_index(x)
        woe = np.append(self.woe, 0.0)  # a trailing neutral value for "no bin"
        return woe[np.where(idx < 0, len(self.woe), idx)]


def _fit_numeric(name: str, x: pd.Series, y: np.ndarray) -> FeatureBins:
    v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    miss = np.isnan(v)
    total_bad, total_good = float(y.sum()), float((1 - y).sum())
    xv, yv = v[~miss], y[~miss]
    qs = np.quantile(xv, np.linspace(0, 1, MAX_BINS + 1)[1:-1])
    edges = np.unique(qs)
    idx = np.searchsorted(edges, xv, side="right")
    nb = len(edges) + 1
    bad = np.bincount(idx, weights=yv, minlength=nb)
    tot = np.bincount(idx, minlength=nb).astype(float)
    keep = tot > 0
    # Pool tiny bins into their smaller neighbour before the monotone pass.
    groups = [[bad[i], tot[i], i] for i in range(nb) if keep[i]]
    min_n = MIN_BIN_SHARE * len(xv)
    while len(groups) > 1:
        sizes = [g[1] for g in groups]
        j = int(np.argmin(sizes))
        if sizes[j] >= min_n:
            break
        k = (
            j - 1
            if j == len(groups) - 1
            else (j + 1 if j == 0 else (j - 1 if sizes[j - 1] <= sizes[j + 1] else j + 1))
        )
        lo, hi = sorted((j, k))
        groups[lo] = [groups[lo][0] + groups[hi][0], groups[lo][1] + groups[hi][1], groups[hi][2]]
        del groups[hi]
    bad_g = np.array([g[0] for g in groups])
    tot_g = np.array([g[1] for g in groups])
    best = None
    for inc in (True, False):
        pooled = _pav(bad_g, tot_g, inc)
        b = np.array([p[0] for p in pooled])
        t = np.array([p[1] for p in pooled])
        iv = _iv(b, t - b, total_bad, total_good)
        if best is None or iv > best[0]:
            best = (iv, pooled)
    pooled = best[1]  # type: ignore[index]
    last_bins = [int(groups[int(p[2])][2]) for p in pooled]
    cuts = np.array([edges[b] for b in last_bins[:-1]], dtype=float)
    b = np.array([p[0] for p in pooled])
    t = np.array([p[1] for p in pooled])
    n_miss = int(miss.sum())
    missing_bin = -1
    if n_miss > 0:
        mb, mt = float(y[miss].sum()), float(n_miss)
        if n_miss >= MIN_BIN_SHARE * len(v):
            b, t = np.append(b, mb), np.append(t, mt)
            missing_bin = len(b) - 1
        else:  # too few missing rows for their own bin: fold into the nearest bad rate
            j = int(np.argmin(np.abs(b / t - mb / mt)))
            b[j] += mb
            t[j] += mt
            missing_bin = j
    good = t - b
    woe = _woe(b, good, total_bad, total_good)
    iv = _iv(b, good, total_bad, total_good)
    labels = []
    for i in range(len(cuts) + 1):
        if i == 0:
            labels.append(f"< {cuts[0]:.4g}" if len(cuts) else "all")
        elif i == len(cuts):
            labels.append(f">= {cuts[-1]:.4g}")
        else:
            labels.append(f"{cuts[i - 1]:.4g} to < {cuts[i]:.4g}")
    n_main = len(cuts) + 1
    if missing_bin >= n_main:
        labels.append("MISSING")
    return FeatureBins(
        name, "numeric", labels, woe, t, b / t, iv, edges=cuts, missing_bin=missing_bin
    )


def _fit_categorical(name: str, x: pd.Series, y: np.ndarray) -> FeatureBins:
    s = x.astype("object").where(x.notna(), "MISSING").astype(str)
    share = s.value_counts(normalize=True)
    rare = set(share[share < MIN_LEVEL_SHARE].index) - {"MISSING"}
    s = s.where(~s.isin(rare), "OTHER")
    total_bad, total_good = float(y.sum()), float((1 - y).sum())
    df = pd.DataFrame({"lvl": s.to_numpy(), "y": y})
    g = df.groupby("lvl")["y"].agg(["sum", "count"])
    b, t = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    good = t - b
    levels = {lvl: i for i, lvl in enumerate(g.index)}
    for r in rare:
        levels[r] = levels.get("OTHER", -1)
    return FeatureBins(
        name,
        "categorical",
        list(g.index),
        _woe(b, good, total_bad, total_good),
        t,
        b / t,
        _iv(b, good, total_bad, total_good),
        levels=levels,
        unseen_bin=levels.get("OTHER", -1),
    )


class WoEScorecard:
    """Fit on train only. `fit` bins, filters on IV and fits the logistic regression."""

    def __init__(self, numeric: list[str], categorical: list[str], min_iv: float = MIN_IV):
        self.numeric = numeric
        self.categorical = categorical
        self.min_iv = min_iv
        self.bins: dict[str, FeatureBins] = {}
        self.selected: list[str] = []
        self.dropped: dict[str, float] = {}
        self.lr: LogisticRegression | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> WoEScorecard:
        yv = np.asarray(y, dtype=float)
        for c in self.numeric:
            self.bins[c] = _fit_numeric(c, X[c], yv)
        for c in self.categorical:
            self.bins[c] = _fit_categorical(c, X[c], yv)
        self.selected = sorted(
            (c for c, b in self.bins.items() if b.iv >= self.min_iv),
            key=lambda c: -self.bins[c].iv,
        )
        self.dropped = {c: b.iv for c, b in self.bins.items() if b.iv < self.min_iv}
        # Refit, dropping the feature with the most negative coefficient each round, until
        # every coefficient is positive. A negative coefficient on a WoE column means the
        # feature's direction flipped against its own bins, which a scorecard cannot show.
        self.sign_dropped: list[str] = []
        W = self.woe_matrix(X)
        while True:
            self.lr = LogisticRegression(max_iter=1000).fit(W, yv)
            coef = self.lr.coef_[0]
            if coef.min() > 0 or len(self.selected) == 1:
                break
            j = int(np.argmin(coef))
            self.sign_dropped.append(self.selected.pop(j))
            W = np.delete(W, j, axis=1)
        return self

    def woe_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.bins[c].transform(X[c]) for c in self.selected])

    def predict_pd(self, X: pd.DataFrame) -> Array:
        assert self.lr is not None
        return np.asarray(self.lr.predict_proba(self.woe_matrix(X))[:, 1], dtype=np.float64)

    def points_table(self) -> pd.DataFrame:
        """One row per feature bin: the points it adds. Score = sum of one row per feature."""
        assert self.lr is not None
        n = len(self.selected)
        b0 = float(self.lr.intercept_[0])
        rows = []
        for c, coef in zip(self.selected, self.lr.coef_[0], strict=True):
            fb = self.bins[c]
            pts = -FACTOR * (coef * fb.woe + b0 / n) + OFFSET / n
            for i, lab in enumerate(fb.labels):
                rows.append(
                    {
                        "feature": c,
                        "bin": lab,
                        "n_train": int(fb.counts[i]),
                        "bad_rate": float(fb.bad_rates[i]),
                        "woe": float(fb.woe[i]),
                        "coef": float(coef),
                        "points": float(pts[i]),
                    }
                )
        return pd.DataFrame(rows)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Points for each row, from the bins. Equals OFFSET - FACTOR * logit(PD)."""
        assert self.lr is not None
        n = len(self.selected)
        b0 = float(self.lr.intercept_[0])
        total = np.zeros(len(X))
        for c, coef in zip(self.selected, self.lr.coef_[0], strict=True):
            total += -FACTOR * (coef * self.bins[c].transform(X[c]) + b0 / n) + OFFSET / n
        return total


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index from two arrays of bin shares."""
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_psi(sc: WoEScorecard, X_ref: pd.DataFrame, X_new: pd.DataFrame) -> dict[str, float]:
    out = {}
    for c in sc.selected:
        fb = sc.bins[c]
        k = len(fb.woe)
        ref = np.bincount(fb.bin_index(X_ref[c])[fb.bin_index(X_ref[c]) >= 0], minlength=k)
        new = np.bincount(fb.bin_index(X_new[c])[fb.bin_index(X_new[c]) >= 0], minlength=k)
        out[c] = psi(ref / ref.sum(), new / new.sum())
    return out


def score_psi(s_ref: np.ndarray, s_new: np.ndarray, n_bins: int = 10) -> float:
    """PSI of the score, using decile cuts taken from the reference (train) scores."""
    cuts = np.unique(np.quantile(s_ref, np.linspace(0, 1, n_bins + 1)[1:-1]))
    ref = np.bincount(np.searchsorted(cuts, s_ref, side="right"), minlength=len(cuts) + 1)
    new = np.bincount(np.searchsorted(cuts, s_new, side="right"), minlength=len(cuts) + 1)
    return psi(ref / ref.sum(), new / new.sum())


def approved_bad_rate(y: Array, pd_hat: Array, threshold: float) -> dict[str, float]:
    y = np.asarray(y)
    approved = np.asarray(pd_hat) < threshold
    return {
        "decline_rate": float(1 - approved.mean()),
        "approved_share": float(approved.mean()),
        "bad_rate_approved": float(y[approved].mean()),
        "bad_rate_declined": float(y[~approved].mean()),
    }
