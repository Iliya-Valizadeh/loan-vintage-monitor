"""Checks from decision 0004: linked defaults, a recalibration, and more split dates.

Run with `make drift`. Reads the filtered loan table and writes reports/drift_checks.json.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from statistics import NormalDist
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config as C
from .data import CATEGORICAL, FEATURES, NUMERIC, load_clean, split_by_date
from .metrics import Array, auc, brier
from .models import LgbmModel
from .monitor import quarter_label, traffic_light
from .scorecard import WoEScorecard

NORMAL = NormalDist()
MODELS = ("scorecard", "lightgbm")
SPLIT_YEARS = (2010, 2011, 2012)
LEAVES = (7, 15, 31)
LEAF_SIZES = (200, 1000)


def basel_retail_correlation(pd_: float) -> float:
    """Asset correlation for other retail loans in the Basel internal ratings formula."""
    w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    return float(0.03 * w + 0.16 * (1 - w))


def fitted_correlation(rates: Array) -> float:
    """Correlation implied by how much default rates moved between quarters.

    In the one-factor model N^-1(rate) has variance r / (1 - r) when the true rate is fixed.
    """
    v = float(np.var([NORMAL.inv_cdf(float(d)) for d in rates], ddof=1))
    return v / (1 + v)


def vasicek_z(predicted: float, observed: float, r: float) -> float:
    """How surprising the observed rate is when defaults share one factor."""
    top = np.sqrt(1 - r) * NORMAL.inv_cdf(observed) - NORMAL.inv_cdf(predicted)
    return float(top / np.sqrt(r))


def shift_to_mean(p: Array, target: float) -> float:
    """The constant that, added to every log odds, makes the mean of `p` equal `target`."""
    logit = np.log(p / (1 - p))
    lo, hi = -5.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if float((1 / (1 + np.exp(-(logit + mid)))).mean()) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def apply_shift(p: Array, shift: float) -> Array:
    out: Array = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + shift)))
    return out


def linked_default_test(q: pd.DataFrame, r_fitted: float) -> dict[str, Any]:
    """Colours for each quarter under the Basel and the fitted correlation."""
    out: dict[str, Any] = {}
    for m in MODELS:
        pairs = list(zip(q[f"mean_pd_{m}"], q["bad_rate"], strict=True))
        rs = {
            "basel": [basel_retail_correlation(float(p)) for p, _ in pairs],
            "fitted": [r_fitted] * len(pairs),
        }
        out[m] = {}
        for name, r in rs.items():
            z = [vasicek_z(float(p), float(d), ri) for (p, d), ri in zip(pairs, r, strict=True)]
            flags = traffic_light(np.asarray(z))
            out[m][name] = {
                "z": [round(v, 4) for v in z],
                "largest": round(float(np.asarray(z)[np.argmax(np.abs(z))]), 4),
                "n_amber": flags.count("amber"),
                "n_red": flags.count("red"),
                "n_quarters": len(z),
            }
    return out


def recalibration(df: pd.DataFrame, p: dict[str, Array]) -> dict[str, Any]:
    """Score no shift, a shift a lender could have made, and a hindsight shift."""
    quarters = pd.PeriodIndex(df["issue_q"], freq="Q")
    y = df["bad"].to_numpy(dtype=np.float64)
    amount = df["loan_amnt"].to_numpy(dtype=np.float64)
    test_q = [t for t in sorted(set(quarters)) if t >= pd.Period("2014Q1", "Q")]
    term = C.TERM_MONTHS // 3

    def shifted(m: str, t: pd.Period, last: pd.Period | None) -> Array:
        now = p[m][quarters == t]
        if last is None:
            return now
        group = (quarters <= last) & (quarters > last - 4)
        return apply_shift(now, shift_to_mean(p[m][group], float(y[group].mean())))

    rules: dict[str, Callable[[pd.Period], pd.Period | None]] = {
        "none": lambda t: None,
        "in_time": lambda t: t - term - 1,
        "hindsight": lambda t: t - 1,
    }
    out: dict[str, Any] = {"first_group_in_time": str(test_q[0] - term - 1)}
    for m in MODELS:
        out[m] = {}
        for name, last in rules.items():
            preds = [shifted(m, t, last(t)) for t in test_q]
            gaps = [
                float(a.mean() - y[quarters == t].mean())
                for a, t in zip(preds, test_q, strict=True)
            ]
            all_p = np.concatenate(preds)
            all_y = np.concatenate([y[quarters == t] for t in test_q])
            all_amt = np.concatenate([amount[quarters == t] for t in test_q])
            out[m][name] = {
                "mean_abs_gap": float(np.mean(np.abs(gaps))),
                "last_gap": gaps[-1],
                "brier": brier(all_y, all_p),
                "bad_balance_millions": round(float((all_y * all_amt).sum()) / 1e6, 1),
                "predicted_bad_balance_millions": round(float((all_p * all_amt).sum()) / 1e6, 1),
            }
    return out


def tune_lightgbm(train: pd.DataFrame, last_day: pd.Timestamp) -> dict[str, int]:
    """Pick leaves, leaf size and tree count on the last 12 months of training."""
    cut = last_day - pd.DateOffset(years=1)
    fit, val = train[train["issue_d"] <= cut], train[train["issue_d"] > cut]
    best: tuple[float, dict[str, int]] = (-1.0, {})
    for leaves in LEAVES:
        for size in LEAF_SIZES:
            params = {"num_leaves": leaves, "min_child_samples": size}
            m = LgbmModel({**params, "n_estimators": 1000})
            for c in CATEGORICAL:
                m.categories[c] = sorted(fit[c].dropna().astype(str).unique())
            m.clf.fit(
                m.frame(fit),
                fit["bad"],
                eval_set=[(m.frame(val), val["bad"])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
            )
            score = float(m.clf.best_score_["valid_0"]["auc"])
            if score > best[0]:
                best = (score, {**params, "n_estimators": int(m.clf.best_iteration_ or 1)})
    return best[1]


def paired_gain_interval(
    y: Array, new: Array, old: Array, n_boot: int, seed: int = C.SEED
) -> tuple[float, float]:
    """95% bootstrap interval for the ROC-AUC gain, with both models on the same rows.

    Rows are sorted once and each resample is a set of counts, so a large test set is fast.
    """

    def prepared(p: Array) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        order = np.argsort(p, kind="mergesort")
        starts = np.flatnonzero(np.r_[True, np.diff(p[order]) > 0])
        return order, starts

    sides = [prepared(new), prepared(old)]
    rng = np.random.default_rng(seed)
    n = len(y)
    gains = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        a = []
        for order, starts in sides:
            good = np.add.reduceat((w * (1 - y))[order], starts)
            bad = np.add.reduceat((w * y)[order], starts)
            below = np.cumsum(good) - good / 2
            a.append(float((bad * below).sum() / (bad.sum() * good.sum())))
        gains.append(a[0] - a[1])
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def split_check(df: pd.DataFrame, year: int, n_boot: int) -> dict[str, Any]:
    """Train to the end of `year`, skip a year, test on the next two."""
    end = pd.Timestamp(year, 12, 31)
    train = df[df["issue_d"] <= end]
    first, last = pd.Timestamp(year + 2, 1, 1), pd.Timestamp(year + 3, 12, 31)
    test = df[(df["issue_d"] >= first) & (df["issue_d"] <= last)]
    y = test["bad"].to_numpy(dtype=np.float64)
    sc = WoEScorecard(NUMERIC, CATEGORICAL).fit(train[FEATURES], train["bad"])
    chosen = tune_lightgbm(train, end)
    p: dict[str, Array] = {
        "scorecard": sc.predict_pd(test),
        "fixed": LgbmModel().fit(train).predict_pd(test),
        "tuned": LgbmModel(chosen).fit(train).predict_pd(test),
    }
    out: dict[str, Any] = {
        "n_train": len(train),
        "n_test": len(test),
        "chosen": chosen,
        "roc_auc": {m: auc(y, v) for m, v in p.items()},
    }
    for m in ("fixed", "tuned"):
        lo, hi = paired_gain_interval(y, p[m], p["scorecard"], n_boot)
        out[f"gain_{m}"] = {
            "value": out["roc_auc"][m] - out["roc_auc"]["scorecard"],
            "low": lo,
            "high": hi,
            "worth_using": lo > C.AUC_DROP_FLAG,
        }
    return out


def run(df: pd.DataFrame, n_boot: int = 500) -> dict[str, Any]:
    train = split_by_date(df)["train"]
    sc = WoEScorecard(NUMERIC, CATEGORICAL).fit(train[FEATURES], train["bad"])
    gb = LgbmModel().fit(train)
    p = {"scorecard": sc.predict_pd(df), "lightgbm": gb.predict_pd(df)}

    label = df["issue_q"].map(quarter_label)
    by_q = pd.DataFrame(
        {"q": label, "bad_rate": df["bad"], **{f"mean_pd_{m}": p[m] for m in MODELS}}
    ).groupby("q")
    q = by_q.mean()
    n = by_q.size()
    old = q[(q.index <= "2012-Q4") & (n >= 1000)]
    r_fitted = fitted_correlation(old["bad_rate"].to_numpy(dtype=np.float64))
    later = q[q.index >= "2013-Q1"]
    return {
        "correlation": {
            "basel_first_quarter": basel_retail_correlation(
                float(later["mean_pd_scorecard"].iloc[0])
            ),
            "fitted": r_fitted,
            "n_quarters_fitted": len(old),
        },
        "linked_default_test": linked_default_test(later, r_fitted),
        "recalibration": recalibration(df, p),
        "splits": {str(y): split_check(df, y, n_boot) for y in SPLIT_YEARS},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    result = run(load_clean(), a.n_boot)
    path = C.REPORTS_DIR / "drift_checks.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
