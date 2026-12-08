"""Tests for the quarterly sampling-error, calibration back-test and rolling AUC checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from loan_vintage_monitor import config as C
from loan_vintage_monitor import evaluate, metrics, monitor
from loan_vintage_monitor.synthetic import make_loans


def _table(
    auc: list[float], se: float = 0.003, n: int = 50_000, bad: float = 0.14, pd_mean: float = 0.14
) -> Any:
    """A quarterly table with the columns `add_quarterly_checks` reads."""
    k = len(auc)
    return pd.DataFrame(
        {
            "issue_quarter": [f"2014-Q{i}" for i in range(1, k + 1)],
            "n_loans": [n] * k,
            "bad_rate": [bad] * k,
            "mean_pd_scorecard": [pd_mean] * k,
            "mean_pd_lightgbm": [pd_mean] * k,
            "auc_scorecard": auc,
            "auc_lightgbm": auc,
            "auc_se_scorecard": [se] * k,
            "auc_se_lightgbm": [se] * k,
        }
    )


def test_auc_se_matches_a_bootstrap_on_synthetic_scores() -> None:
    rng = np.random.default_rng(7)
    n = 6000
    y = (rng.random(n) < 0.14).astype(np.float64)
    score = y * 0.45 + rng.random(n)  # AUC well above 0.5
    se = monitor.auc_se(y, score)
    draws = []
    for _ in range(400):
        i = rng.integers(0, n, n)
        draws.append(metrics.auc(y[i], score[i]))
    boot_se = float(np.std(draws, ddof=1))
    assert abs(se - boot_se) / boot_se < 0.15


def test_auc_se_handles_ties_and_shrinks_with_more_loans() -> None:
    rng = np.random.default_rng(2)

    def draw(n: int) -> tuple[Any, Any]:
        y = (rng.random(n) < 0.14).astype(np.float64)
        return y, np.round(y * 0.3 + rng.random(n), 1)  # coarse scores, many ties

    small = monitor.auc_se(*draw(4000))
    large = monitor.auc_se(*draw(40000))
    assert 0 < large < small / 2


def test_calibration_z_sign_and_light() -> None:
    n = 40_000
    assert float(monitor.calibration_z(0.14, 0.14, n)) == 0
    over = monitor.calibration_z(0.16, 0.14, n)  # predicts more defaults than observed
    under = monitor.calibration_z(0.12, 0.14, n)
    assert float(over) > 0 > float(under)
    assert monitor.traffic_light(np.array([0.5, -2.0, 3.0, -4.0])) == [
        "green",
        "amber",
        "amber",
        "red",
    ]


def test_rolling_check_waits_for_a_full_window_and_flags_a_real_drop() -> None:
    flat = [0.64] * C.ROLLING_WINDOW
    out = monitor.add_quarterly_checks(_table([*flat, 0.64, 0.60]))
    col = out["auc_vs_prior_scorecard"]
    assert col.iloc[: C.ROLLING_WINDOW].isna().all()
    assert not out["auc_rolling_flag_scorecard"].iloc[: C.ROLLING_WINDOW + 1].any()
    assert bool(out["auc_rolling_flag_scorecard"].iloc[-1])
    assert col.iloc[-1] == pytest.approx(0.04, abs=1e-9)  # positive means AUC fell


def test_rolling_check_ignores_a_drop_inside_the_sampling_band() -> None:
    # A 0.012 drop is over the plan's 0.01 flag but under 1.96 standard errors of 0.01.
    noisy = _table([0.64] * C.ROLLING_WINDOW + [0.628], se=0.01)
    out = monitor.add_quarterly_checks(noisy)
    assert out["auc_vs_prior_scorecard"].iloc[-1] > C.AUC_DROP_FLAG
    assert not out["auc_rolling_flag_scorecard"].iloc[-1]


def test_rolling_check_needs_the_plan_size_even_when_the_quarter_is_precise() -> None:
    # A 0.008 drop beats 1.96 standard errors of 0.001 but is under the plan's 0.01 flag.
    out = monitor.add_quarterly_checks(_table([0.64] * C.ROLLING_WINDOW + [0.632], se=0.001))
    assert out["auc_vs_prior_scorecard"].iloc[-1] > C.Z_AMBER * 0.001
    assert not out["auc_rolling_flag_scorecard"].iloc[-1]


def test_calibration_flag_fires_when_the_gap_is_large_for_the_sample() -> None:
    out = monitor.add_quarterly_checks(_table([0.64] * 5, pd_mean=0.16))
    assert set(out["calibration_flag_scorecard"]) == {"red"}
    ok = monitor.add_quarterly_checks(_table([0.64] * 5, pd_mean=0.1405))
    assert set(ok["calibration_flag_scorecard"]) == {"green"}


def test_summary_counts_and_first_quarters() -> None:
    t = _table([0.64] * 6 + [0.60], pd_mean=0.14)
    t.loc[2:, "mean_pd_scorecard"] = 0.16  # over-predicts from the third quarter
    out = monitor.add_quarterly_checks(t)
    s = monitor.quarterly_check_summary(out)
    sc = s["scorecard"]
    assert sc["first_quarter_calibration_red"] == "2014-Q3"
    assert sc["n_calibration_red"] == 5
    assert sc["n_quarters_rolling_checked"] == 3
    assert sc["n_rolling_auc_flags"] == 1
    assert sc["first_quarter_rolling_auc_flag"] == "2014-Q7"
    assert s["lightgbm"]["n_calibration_amber_or_red"] == 0


def test_evaluation_reports_the_quarterly_checks() -> None:
    m, tables = evaluate.run_evaluation(make_loans(12000, seed=3), n_boot=10)
    q = tables["quarterly"]
    for col in ("auc_se_scorecard", "calibration_z_lightgbm", "auc_rolling_flag_scorecard"):
        assert col in q.columns
    checks = m["monitoring"]["quarterly_checks"]
    assert checks["scorecard"]["n_quarters"] == len(q) == 12
    assert checks["scorecard"]["n_quarters_rolling_checked"] == len(q) - C.ROLLING_WINDOW


def test_compare_metrics_reports_each_difference() -> None:
    a = {"x": 0.5, "y": [1, 2], "z": {"k": "a"}, "n": None}
    assert evaluate.compare_metrics(a, {**a}) == []
    assert evaluate.compare_metrics(a, {**a, "x": 0.5 + 1e-9}, tol=1e-6) == []
    diffs = evaluate.compare_metrics(a, {"x": 0.6, "y": [1, 3], "z": {"k": "b"}, "n": None, "w": 1})
    assert len(diffs) == 4
    assert any(d.startswith("x:") for d in diffs)
    assert any(d.startswith("y[1]:") for d in diffs)
    assert any(d.startswith("z.k:") for d in diffs)
    assert any(d.startswith("w:") and "only in new" in d for d in diffs)
    assert evaluate.compare_metrics([1], [1, 2]) == [": length 1 against 2"]


def test_check_mode_passes_on_a_match_and_names_the_number_that_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    loans = make_loans(12000, seed=3)
    monkeypatch.setattr(evaluate, "load_clean", lambda: loans)
    monkeypatch.setattr(C, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(C, "FIGURES_DIR", tmp_path / "figures")

    def run(*extra: str) -> int:
        monkeypatch.setattr(sys, "argv", ["evaluate", "--n-boot", "10", *extra])
        return evaluate.main()

    assert run() == 0  # writes the reports the next runs compare with
    capsys.readouterr()
    assert run("--check") == 0
    assert "matches" in capsys.readouterr().out

    path = tmp_path / "metrics.json"
    committed = json.loads(path.read_text(encoding="utf-8"))
    committed["roc_auc"]["out_of_time"]["scorecard"] += 0.01
    path.write_text(json.dumps(committed), encoding="utf-8")
    assert run("--check") == 1
    assert "roc_auc.out_of_time.scorecard" in capsys.readouterr().out
