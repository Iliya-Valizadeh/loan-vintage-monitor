"""Tests on synthetic loans and a tiny fake LendingClub file. No real data needed."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from loan_vintage_monitor import config as C
from loan_vintage_monitor import data, demo, evaluate, metrics, monitor, plots, scorecard
from loan_vintage_monitor.models import LgbmModel
from loan_vintage_monitor.synthetic import make_loans

Array = Any


@pytest.fixture(scope="module")
def loans() -> pd.DataFrame:
    return make_loans(12000, seed=3)


def test_split_by_date_has_no_overlap_and_respects_time(loans: pd.DataFrame) -> None:
    parts = data.split_by_date(loans)
    assert sum(len(p) for p in parts.values()) == len(loans)
    assert parts["train"].index.intersection(parts["in_time"].index).empty
    assert parts["train"]["issue_d"].max() <= pd.Timestamp(C.TRAIN_END)
    assert parts["in_time"]["issue_d"].max() <= pd.Timestamp(C.TRAIN_END)
    assert parts["calibration"]["issue_d"].min() > pd.Timestamp(C.TRAIN_END)
    assert parts["calibration"]["issue_d"].max() <= pd.Timestamp(C.CAL_END)
    assert parts["test"]["issue_d"].min() > pd.Timestamp(C.CAL_END)
    share = len(parts["in_time"]) / (len(parts["in_time"]) + len(parts["train"]))
    assert abs(share - C.IN_TIME_HOLDOUT) < 0.01


def test_numeric_bins_are_monotone_and_points_add_up(loans: pd.DataFrame) -> None:
    train = data.split_by_date(loans)["train"]
    sc = scorecard.WoEScorecard(data.NUMERIC, data.CATEGORICAL).fit(
        train[data.FEATURES], train["bad"]
    )
    assert sc.selected
    assert sc.lr is not None and sc.lr.coef_.min() > 0
    for fb in sc.bins.values():
        if fb.kind == "numeric":
            rates = fb.bad_rates[: len(fb.edges) + 1]
            d = np.diff(rates)
            assert np.all(d >= -1e-12) or np.all(d <= 1e-12), fb.name
    p = np.clip(sc.predict_pd(train), 1e-9, 1 - 1e-9)
    expected = scorecard.OFFSET - scorecard.FACTOR * np.log(p / (1 - p))
    assert np.allclose(sc.score(train), expected, atol=1e-6)
    assert np.isclose(scorecard.OFFSET + scorecard.FACTOR * np.log(50), 600)
    assert np.isclose(scorecard.FACTOR * np.log(2), 20)
    assert {"feature", "bin", "woe", "points"} <= set(sc.points_table().columns)


def test_scorecard_handles_missing_and_unseen_levels(loans: pd.DataFrame) -> None:
    train = data.split_by_date(loans)["train"]
    sc = scorecard.WoEScorecard(data.NUMERIC, data.CATEGORICAL).fit(
        train[data.FEATURES], train["bad"]
    )
    X = loans.head(40).copy()
    for c in sc.selected:
        X.loc[X.index[0], c] = np.nan
    for c in data.CATEGORICAL:
        X[c] = X[c].astype("object")
        X.loc[X.index[1], c] = "never seen"
    assert np.isfinite(sc.predict_pd(X)).all()


def test_psi_helpers() -> None:
    same = np.array([0.25, 0.25, 0.5])
    assert scorecard.psi(same, same) == 0
    assert scorecard.psi(same, np.array([0.5, 0.25, 0.25])) > C.PSI_WATCH
    s = np.random.default_rng(0).normal(size=5000)
    cuts = monitor.decile_cuts(s)
    assert monitor.score_psi_from_cuts(cuts, s, s) < 1e-9
    assert monitor.score_psi_from_cuts(cuts, s, s + 2) > C.PSI_ACT


def test_metrics() -> None:
    y = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1, 1], dtype=float)
    p = np.linspace(0.01, 0.9, 10)
    assert metrics.auc(y, p) > 0.8
    assert 0 < metrics.brier(y, p) < 0.5
    assert metrics.ece(y, y) == 0
    r = metrics.approved_bad_rate(y, p, float(np.quantile(p, 0.8)))
    assert r["approved_share"] == 0.8
    assert r["bad_rate_approved"] == 0.125 and r["bad_rate_declined"] == 1.0
    rng = np.random.default_rng(1)
    yy = (rng.random(2000) < 0.3).astype(float)
    good = yy * 0.5 + rng.random(2000)
    noise = rng.random(2000)
    b = metrics.bootstrap_auc(yy, {"a": good, "b": noise}, n_boot=50, diff=("a", "b"))
    assert b["diff"]["lo"] > 0 and b["a"]["lo"] < b["a"]["hi"]


def test_lightgbm_scores_unseen_categories(loans: pd.DataFrame) -> None:
    train = data.split_by_date(loans)["train"]
    gb = LgbmModel().fit(train)
    test = loans.head(30).copy()
    test["purpose"] = "something new"
    p = gb.predict_pd(test)
    assert p.shape == (30,) and ((p >= 0) & (p <= 1)).all()


def test_vintage_curves_rise_and_end_at_bad_rate(loans: pd.DataFrame) -> None:
    curves = monitor.vintage_curves(loans)
    assert (curves.diff().dropna() >= -1e-12).all().all()
    final = loans.groupby(loans["issue_d"].dt.year)["bad"].mean()
    for year in curves.columns:
        assert curves[year].iloc[-1] <= final[year] + 1e-9
        assert curves[year].iloc[0] == 0


def test_evaluation_end_to_end_and_outputs(
    loans: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m, tables = evaluate.run_evaluation(loans, n_boot=20)
    assert m["data"]["rows"] == len(loans)
    for k in ("scorecard", "lightgbm"):
        assert 0.5 < m["roc_auc"]["out_of_time"][k] <= 1
    # The synthetic data drifts on purpose, so the test period has a higher bad rate.
    assert m["data"]["bad_rate_test"] > m["data"]["bad_rate_train"]
    assert len(tables["quarterly"]) == 12
    assert {"scorecard", "lightgbm"} <= set(m["approved_at_20pct_decline"])

    monkeypatch.setattr(C, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(C, "FIGURES_DIR", tmp_path / "figures")
    evaluate.write_outputs(m, tables)
    assert json.loads((tmp_path / "metrics.json").read_text())["roc_auc"]
    for name in ("quarterly_monitoring.csv", "vintage_curves.csv", "scorecard_table.csv"):
        assert (tmp_path / name).exists()
    assert (tmp_path / "figures" / "vintage_curves.png").stat().st_size > 1000
    assert (tmp_path / "figures" / "quarterly_monitoring.png").stat().st_size > 1000


def test_plot_functions_write_files(loans: pd.DataFrame, tmp_path: Path) -> None:
    out = plots.plot_vintage_curves(monitor.vintage_curves(loans), tmp_path / "v.png")
    assert out.exists()


def test_first_quarter() -> None:
    q = pd.DataFrame({"issue_quarter": ["2014-Q1", "2014-Q2"], "x": [0.0, 0.5]})
    assert monitor.first_quarter(q, q["x"] > 0.1) == "2014-Q2"
    assert monitor.first_quarter(q, q["x"] > 9) is None


def _fake_lending_club_file(path: Path) -> None:
    cols = [
        "term", "loan_status", "issue_d", "last_pymnt_d", "earliest_cr_line", "loan_amnt",
        "annual_inc", "dti", "fico_range_low", "fico_range_high", "delinq_2yrs",
        "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc",
        "pub_rec", "revol_bal", "revol_util", "total_acc", "collections_12_mths_ex_med",
        "pub_rec_bankruptcies", "emp_length", "home_ownership", "verification_status",
        "purpose", "addr_state",
    ]  # fmt: skip

    def row(term: str, status: str, issue: str) -> list[str]:
        return [
            term, status, issue, "Mar-2014", "Jan-2000", "10000", "50000", "12.5", "700", "704",
            "0", "1", "", "", "8", "0", "5000", "45.5%", "20", "0", "0", "5 years", "RENT",
            "Verified", "credit_card", "CA",
        ]  # fmt: skip

    rows = [
        row(" 36 months", "Fully Paid", "Jan-2012"),
        row(" 36 months", "Charged Off", "Feb-2012"),
        row(" 36 months", "Default", "Mar-2012"),
        row(" 36 months", "Current", "Mar-2012"),  # dropped: still open
        row(" 60 months", "Fully Paid", "Mar-2012"),  # dropped: 60 months
        row(" 36 months", "Fully Paid", "Jan-2016"),  # dropped: issued after the cutoff
        row(" 36 months", "Does not meet the credit policy. Status:Fully Paid", "Jan-2012"),
    ]
    text = ",".join(cols) + "\n" + "\n".join(",".join(r) for r in rows) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)


def test_build_clean_file_applies_the_population_rules(tmp_path: Path) -> None:
    src, dest = tmp_path / "raw.csv.gz", tmp_path / "clean.parquet"
    _fake_lending_club_file(src)
    assert data.build_clean_file(src, dest) == 3
    df = data.load_clean(dest)
    assert sorted(df["bad"]) == [0, 1, 1]
    assert df["revol_util"].iloc[0] == 45.5
    assert df["fico"].iloc[0] == 702
    assert set(data.FEATURES) <= set(df.columns)


def test_demo_runs_and_prints(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo.main() == 0
    out = capsys.readouterr().out
    assert "Synthetic loans" in out and "ROC-AUC" in out


def test_inputs_exclude_the_lenders_grade_and_post_origination_fields() -> None:
    banned = {
        "grade", "sub_grade", "int_rate", "installment", "funded_amnt", "total_pymnt",
        "recoveries", "last_pymnt_d", "last_fico_range_high", "out_prncp", "loan_status",
        "bad", "months_on_book", "issue_d",
    }  # fmt: skip
    assert banned.isdisjoint(data.FEATURES)


def test_evaluation_is_reproducible(loans: pd.DataFrame) -> None:
    a, _ = evaluate.run_evaluation(loans, n_boot=10)
    b, _ = evaluate.run_evaluation(loans, n_boot=10)
    assert a == b
