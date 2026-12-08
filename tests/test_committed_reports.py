"""The committed files in reports/ must agree with each other and with the code.

CI cannot rerun `make eval` because the Kaggle file is not in the repo. These tests catch
the next best thing: a change that leaves reports/metrics.json, the quarterly table and
the vintage table telling different stories, or a table the current code would not make.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from loan_vintage_monitor import config as C
from loan_vintage_monitor import monitor

MODELS = ("scorecard", "lightgbm")


@pytest.fixture(scope="module")
def m() -> Any:
    return json.loads((C.REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def q() -> pd.DataFrame:
    return pd.read_csv(C.REPORTS_DIR / "quarterly_monitoring.csv")


def test_split_sizes_add_up(m: Any) -> None:
    d = m["data"]
    assert d["train"] + d["in_time_holdout"] + d["calibration"] + d["test"] == d["rows"]


def test_quarters_add_up_to_the_calibration_and_test_parts(m: Any, q: pd.DataFrame) -> None:
    year = q["issue_quarter"].str[:4].astype(int)
    assert q.loc[year == 2013, "n_loans"].sum() == m["data"]["calibration"]
    test = q[year >= 2014]
    assert test["n_loans"].sum() == m["data"]["test"]
    assert len(test) == m["data"]["n_test_quarters"]
    weighted = (test["bad_rate"] * test["n_loans"]).sum() / test["n_loans"].sum()
    assert weighted == pytest.approx(m["data"]["bad_rate_test"], abs=1e-4)


@pytest.mark.parametrize("model", MODELS)
def test_derived_columns_follow_from_the_columns_they_come_from(
    m: Any, q: pd.DataFrame, model: str
) -> None:
    gap = q[f"mean_pd_{model}"] - q["bad_rate"]
    assert np.allclose(q[f"calibration_gap_{model}"], gap, atol=2e-5)
    drop = m["roc_auc"]["in_time"][model] - q[f"auc_{model}"]
    assert np.allclose(q[f"auc_drop_{model}"], drop, atol=2e-5)
    assert q[f"auc_{model}"].between(0.5, 1).all()
    assert (q[f"auc_se_{model}"] > 0).all()


@pytest.mark.parametrize("model", MODELS)
def test_summary_numbers_match_the_quarterly_table(m: Any, q: pd.DataFrame, model: str) -> None:
    mon = m["monitoring"]
    assert mon[model]["max_score_psi"] == pytest.approx(q[f"score_psi_{model}"].max(), abs=1e-5)
    assert mon["max_feature_psi_any_quarter"] == pytest.approx(q["max_feature_psi"].max(), abs=1e-5)


@pytest.mark.parametrize("model", MODELS)
def test_quarterly_checks_in_the_table_are_what_the_code_makes(
    m: Any, q: pd.DataFrame, model: str
) -> None:
    """Rebuild the check columns from the plain columns and compare with the committed ones."""
    base = q[[c for c in q.columns if not c.startswith(("calibration_z", "calibration_flag"))]]
    base = base[[c for c in base.columns if not c.startswith(("auc_vs_prior", "auc_rolling"))]]
    again = monitor.add_quarterly_checks(base)
    # The table is rounded to 5 places, so z moves a little. The class of each flag may
    # differ only when z sits next to a cut, so compare the z values, not the labels.
    assert np.allclose(again[f"calibration_z_{model}"], q[f"calibration_z_{model}"], atol=0.05)
    got = monitor.traffic_light(q[f"calibration_z_{model}"].to_numpy())
    assert got == list(q[f"calibration_flag_{model}"])
    assert np.allclose(
        again[f"auc_vs_prior_{model}"], q[f"auc_vs_prior_{model}"], atol=2e-5, equal_nan=True
    )
    checks = m["monitoring"]["quarterly_checks"][model]
    flags = q[f"calibration_flag_{model}"]
    assert checks["n_quarters"] == len(q)
    assert checks["n_calibration_red"] == int((flags == "red").sum())
    assert checks["n_calibration_amber_or_red"] == int((flags != "green").sum())
    assert checks["n_rolling_auc_flags"] == int(q[f"auc_rolling_flag_{model}"].sum())
    assert checks["n_quarters_rolling_checked"] == int(q[f"auc_vs_prior_{model}"].notna().sum())
    assert checks["median_auc_se"] == pytest.approx(q[f"auc_se_{model}"].median(), abs=1e-5)


def test_headline_results_are_inside_their_own_intervals(m: Any) -> None:
    r = m["roc_auc"]
    for model, key in (("scorecard", "ci_scorecard"), ("lightgbm", "ci_lightgbm")):
        assert r[key]["lo"] <= r["out_of_time"][model] <= r[key]["hi"]
        drop = r["in_time"][model] - r["out_of_time"][model]
        assert drop == pytest.approx(r["drop_in_time_to_out_of_time"][model], abs=1e-9)
    gap = r["out_of_time"]["lightgbm"] - r["out_of_time"]["scorecard"]
    assert gap == pytest.approx(r["gap_lightgbm_minus_scorecard"], abs=1e-9)
    assert r["n_boot"] == C.N_BOOT


def test_vintage_curves_only_rise_and_stay_between_zero_and_one() -> None:
    v = pd.read_csv(C.REPORTS_DIR / "vintage_curves.csv", index_col="months_on_book")
    assert v.index.is_monotonic_increasing and v.index[0] == 0
    assert (v.diff().dropna() >= -1e-9).all().all()
    assert v.to_numpy().min() >= 0 and v.to_numpy().max() <= 1
    assert (v.iloc[0] == 0).all()
