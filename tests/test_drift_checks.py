"""Tests for the linked default test, the recalibration and the fast paired bootstrap."""

from __future__ import annotations

import json
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest

from loan_vintage_monitor import config as C
from loan_vintage_monitor import drift_checks as D
from loan_vintage_monitor.metrics import bootstrap_auc
from loan_vintage_monitor.synthetic import make_loans


@pytest.fixture(scope="module")
def saved() -> Any:
    return json.loads((C.REPORTS_DIR / "drift_checks.json").read_text(encoding="utf-8"))


def test_basel_correlation_has_the_published_ends() -> None:
    assert D.basel_retail_correlation(1e-9) == pytest.approx(0.16, abs=1e-6)
    assert D.basel_retail_correlation(1.0) == pytest.approx(0.03, abs=1e-6)


def test_linked_default_z_is_right_for_a_simulated_economy() -> None:
    rng = np.random.default_rng(1)
    r, p = 0.05, 0.14
    n = NormalDist()
    factor = rng.standard_normal(20_000)
    rates = [n.cdf((n.inv_cdf(p) + np.sqrt(r) * f) / np.sqrt(1 - r)) for f in factor]
    z = np.array([D.vasicek_z(p, d, r) for d in rates])
    assert z.mean() == pytest.approx(0, abs=0.03)
    assert z.std() == pytest.approx(1, abs=0.02)
    assert np.mean(np.abs(z) > C.Z_AMBER) == pytest.approx(0.05, abs=0.006)
    assert D.fitted_correlation(np.array(rates)) == pytest.approx(r, abs=0.003)


def test_shift_hits_the_target_rate_and_keeps_the_order() -> None:
    p = np.random.default_rng(2).uniform(0.02, 0.6, 5000)
    q = D.apply_shift(p, D.shift_to_mean(p, 0.2))
    assert q.mean() == pytest.approx(0.2, abs=1e-6)
    assert (np.argsort(q) == np.argsort(p)).all()


def test_fast_paired_bootstrap_matches_the_plain_one() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.15).astype(np.float64)
    a = np.round(y * 0.4 + rng.random(4000), 2)  # rounding makes ties
    b = np.round(y * 0.3 + rng.random(4000), 2)
    lo, hi = D.paired_gain_interval(y, a, b, 200)
    plain = bootstrap_auc(y, {"a": a, "b": b}, 200, diff=("a", "b"))["diff"]
    assert lo == pytest.approx(plain["lo"], abs=0.006)
    assert hi == pytest.approx(plain["hi"], abs=0.006)


def test_in_time_shift_never_uses_an_outcome_that_was_not_known(saved: Any) -> None:
    first = pd.Period(saved["recalibration"]["first_group_in_time"], "Q")
    assert first + C.TERM_MONTHS // 3 < pd.Period("2014Q1", "Q")


def test_the_whole_run_works_on_made_up_loans(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(D, "SPLIT_YEARS", (2012,))
    monkeypatch.setattr(D, "LEAVES", (7,))
    monkeypatch.setattr(D, "LEAF_SIZES", (200,))
    out = D.run(make_loans(20_000), n_boot=20)
    assert set(out) == {"correlation", "linked_default_test", "recalibration", "splits"}
    for m in D.MODELS:
        rules = out["recalibration"][m]
        assert len({round(v["bad_balance"], 2) for v in rules.values()}) == 1


def test_saved_results_agree_with_the_quarterly_table(saved: Any) -> None:
    q = pd.read_csv(C.REPORTS_DIR / "quarterly_monitoring.csv")
    again = D.linked_default_test(q, saved["correlation"]["fitted"])
    for m in D.MODELS:
        for r in ("basel", "fitted"):
            old, new = saved["linked_default_test"][m][r], again[m][r]
            assert (old["n_amber"], old["n_red"]) == (new["n_amber"], new["n_red"])
            assert np.allclose(old["z"], new["z"], atol=2e-3)
