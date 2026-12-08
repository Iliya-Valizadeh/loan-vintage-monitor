"""Monitoring: quarterly PSI, calibration drift and vintage bad-rate curves."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import config as C
from .metrics import auc
from .models import LgbmModel
from .scorecard import WoEScorecard, feature_psi, psi

Array = npt.NDArray[np.float64]


def decile_cuts(ref: Array, n_bins: int = 10) -> Array:
    """Score cuts taken once from the reference period."""
    return np.asarray(np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1])))


def score_psi_from_cuts(cuts: Array, ref: Array, new: Array) -> float:
    """PSI of a score against the reference period, using fixed cuts."""
    r = np.bincount(np.searchsorted(cuts, ref, side="right"), minlength=len(cuts) + 1)
    n = np.bincount(np.searchsorted(cuts, new, side="right"), minlength=len(cuts) + 1)
    return psi(r / r.sum(), n / n.sum())


def quarter_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}-Q{ts.quarter}"


def quarterly_report(
    sc: WoEScorecard,
    gb: LgbmModel,
    train: pd.DataFrame,
    later: pd.DataFrame,
    in_time_auc: dict[str, float],
) -> pd.DataFrame:
    """One row per issue quarter after the training period."""
    p_sc_tr, p_gb_tr = sc.predict_pd(train), gb.predict_pd(train)
    cuts_sc, cuts_gb = decile_cuts(p_sc_tr), decile_cuts(p_gb_tr)
    rows = []
    for q, g in later.groupby("issue_q"):
        y = g["bad"].to_numpy(dtype=np.float64)
        p_sc, p_gb = sc.predict_pd(g), gb.predict_pd(g)
        fpsi = feature_psi(sc, train, g)
        rows.append(
            {
                "issue_quarter": quarter_label(pd.Timestamp(str(q))),
                "n_loans": len(g),
                "bad_rate": float(y.mean()),
                "mean_pd_scorecard": float(p_sc.mean()),
                "mean_pd_lightgbm": float(p_gb.mean()),
                "auc_scorecard": auc(y, p_sc),
                "auc_lightgbm": auc(y, p_gb),
                "auc_se_scorecard": auc_se(y, p_sc),
                "auc_se_lightgbm": auc_se(y, p_gb),
                "score_psi_scorecard": score_psi_from_cuts(cuts_sc, p_sc_tr, p_sc),
                "score_psi_lightgbm": score_psi_from_cuts(cuts_gb, p_gb_tr, p_gb),
                "max_feature_psi": max(fpsi.values()),
                "max_feature_psi_name": max(fpsi, key=lambda k: fpsi[k]),
                "n_features_psi_above_watch": int(sum(v > C.PSI_WATCH for v in fpsi.values())),
            }
        )
    out = pd.DataFrame(rows)
    out["calibration_gap_scorecard"] = out["mean_pd_scorecard"] - out["bad_rate"]
    out["calibration_gap_lightgbm"] = out["mean_pd_lightgbm"] - out["bad_rate"]
    out["auc_drop_scorecard"] = in_time_auc["scorecard"] - out["auc_scorecard"]
    out["auc_drop_lightgbm"] = in_time_auc["lightgbm"] - out["auc_lightgbm"]
    return out


def auc_se(y: Array, p: Array) -> float:
    """DeLong standard error of ROC-AUC, using the fast rank form of Sun and Xu (2014).

    It is the sampling error of one quarter's ROC-AUC when its loans are treated as a
    random draw. Tests compare it with a bootstrap.
    """
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    all_rank = pd.Series(p).rank(method="average").to_numpy()
    rank_pos = pd.Series(p[pos]).rank(method="average").to_numpy()
    rank_neg = pd.Series(p[~pos]).rank(method="average").to_numpy()
    placement_pos = (all_rank[pos] - rank_pos) / n_neg  # share of negatives below each positive
    placement_neg = (
        1 - (all_rank[~pos] - rank_neg) / n_pos
    )  # share of positives above each negative
    var = np.var(placement_pos, ddof=1) / n_pos + np.var(placement_neg, ddof=1) / n_neg
    return float(np.sqrt(var))


def calibration_z(pred: Array | float, observed: Array | float, n: Array | float) -> Array:
    """Binomial z-score of predicted minus observed default rate, as in PD back-testing.

    Positive means the model over-predicts, the same sign as the calibration gap column.
    The predicted rate is treated as the true one. Loans in a quarter are not independent
    (they share the economy), so this overstates how surprising a gap is.
    """
    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    return np.asarray((p - o) / np.sqrt(p * (1 - p) / np.asarray(n, dtype=np.float64)))


def traffic_light(z: Array, amber: float = C.Z_AMBER, red: float = C.Z_RED) -> list[str]:
    """Green, amber or red from the size of |z|."""
    return ["red" if abs(v) > red else "amber" if abs(v) > amber else "green" for v in z]


def add_quarterly_checks(q: pd.DataFrame, window: int = C.ROLLING_WINDOW) -> pd.DataFrame:
    """Add a calibration back-test and a rolling ROC-AUC check to the quarterly table.

    The table needs the `auc_se_*` columns made by `quarterly_report`.
    Rows must be in issue-quarter order. The rolling check compares each quarter with the
    mean ROC-AUC of the `window` quarters before it, so it asks when the model started to
    slip, not whether it differs from the in-time holdout. A quarter has no value until
    `window` earlier quarters exist.
    """
    out = q.copy()
    n = out["n_loans"].to_numpy(dtype=np.float64)
    for m in ("scorecard", "lightgbm"):
        z = calibration_z(out[f"mean_pd_{m}"].to_numpy(), out["bad_rate"].to_numpy(), n)
        out[f"calibration_z_{m}"] = z
        out[f"calibration_flag_{m}"] = traffic_light(z)
        prior = out[f"auc_{m}"].rolling(window).mean().shift(1)
        out[f"auc_vs_prior_{m}"] = prior - out[f"auc_{m}"]  # positive means AUC fell
        out[f"auc_rolling_flag_{m}"] = (out[f"auc_vs_prior_{m}"] > C.AUC_DROP_FLAG) & (
            out[f"auc_vs_prior_{m}"] > C.Z_AMBER * out[f"auc_se_{m}"]
        )
    return out


def quarterly_check_summary(q: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Counts and first quarters from the columns made by `add_quarterly_checks`."""
    out: dict[str, dict[str, object]] = {}
    for m in ("scorecard", "lightgbm"):
        flag = q[f"calibration_flag_{m}"]
        change = q[f"auc_{m}"].diff().abs()
        out[m] = {
            "n_quarters": len(q),
            "n_calibration_amber_or_red": int((flag != "green").sum()),
            "n_calibration_red": int((flag == "red").sum()),
            "first_quarter_calibration_amber_or_red": first_quarter(q, flag != "green"),
            "first_quarter_calibration_red": first_quarter(q, flag == "red"),
            "n_quarters_rolling_checked": int(q[f"auc_vs_prior_{m}"].notna().sum()),
            "n_rolling_auc_flags": int(q[f"auc_rolling_flag_{m}"].sum()),
            "first_quarter_rolling_auc_flag": first_quarter(q, q[f"auc_rolling_flag_{m}"]),
            "median_auc_se": float(q[f"auc_se_{m}"].median()),
            "max_auc_change_between_quarters": float(change.max()),
            "median_auc_change_between_quarters": float(change.median()),
        }
    return out


def first_quarter(df: pd.DataFrame, mask: pd.Series[bool]) -> str | None:
    """Label of the first quarter where `mask` is true, or None."""
    hit = df.loc[mask, "issue_quarter"]
    return str(hit.iloc[0]) if len(hit) else None


def vintage_curves(df: pd.DataFrame, max_month: int = C.TERM_MONTHS) -> pd.DataFrame:
    """Cumulative share of each issue year's loans charged off, by months on book.

    Months on book is the gap from issue date to last payment date, a proxy: the file has
    no charge-off date. The share is of all loans in the vintage, so each curve ends at
    the vintage's final bad rate (less any loan whose proxy falls past the term).
    """
    d = df.assign(year=df["issue_d"].dt.year)
    rows: dict[int, list[float]] = {}
    for year, g in d.groupby("year"):
        bad_m = g.loc[g["bad"] == 1, "months_on_book"].dropna().to_numpy()
        n = len(g)
        rows[int(str(year))] = [float((bad_m <= m).sum() / n) for m in range(max_month + 1)]
    curves = pd.DataFrame(rows, index=pd.RangeIndex(max_month + 1))
    curves.index.name = "months_on_book"
    return curves
