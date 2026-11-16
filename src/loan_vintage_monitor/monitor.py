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
