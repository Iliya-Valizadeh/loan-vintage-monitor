"""Evaluation for `make eval`: the plan in docs/eval_plan.md, run once.

Fits the WoE scorecard and LightGBM on the older vintages, scores a random in-time
holdout and the out-of-time test vintages, and writes every number the docs quote to
reports/metrics.json, plus the monitoring tables and charts.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from . import config as C
from .data import CATEGORICAL, FEATURES, NUMERIC, load_clean, split_by_date
from .metrics import approved_bad_rate, auc, bootstrap_auc, brier, ece
from .models import LgbmModel
from .monitor import first_quarter, quarterly_report, vintage_curves
from .plots import plot_quarterly, plot_vintage_curves
from .scorecard import WoEScorecard, feature_psi

AUC_DROP_FLAG = 0.01  # from the plan: a smaller gap or drop is not material


def run_evaluation(
    df: pd.DataFrame, n_boot: int = C.N_BOOT
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    parts = split_by_date(df)
    train, in_time, cal, test = (parts[k] for k in ("train", "in_time", "calibration", "test"))

    sc = WoEScorecard(NUMERIC, CATEGORICAL).fit(train[FEATURES], train["bad"])
    gb = LgbmModel().fit(train)

    def y_of(d: pd.DataFrame) -> Any:
        return d["bad"].to_numpy(dtype=np.float64)

    y_it, y_te = y_of(in_time), y_of(test)
    p = {
        "in_time": {"scorecard": sc.predict_pd(in_time), "lightgbm": gb.predict_pd(in_time)},
        "cal": {"scorecard": sc.predict_pd(cal), "lightgbm": gb.predict_pd(cal)},
        "test": {"scorecard": sc.predict_pd(test), "lightgbm": gb.predict_pd(test)},
    }

    in_time_auc = {m: auc(y_it, p["in_time"][m]) for m in ("scorecard", "lightgbm")}
    oot_auc = {m: auc(y_te, p["test"][m]) for m in ("scorecard", "lightgbm")}
    boot = bootstrap_auc(y_te, p["test"], n_boot, diff=("lightgbm", "scorecard"))
    drop = {m: in_time_auc[m] - oot_auc[m] for m in oot_auc}

    thresholds = {
        m: float(np.quantile(p["cal"][m], 1 - C.DECLINE_RATE)) for m in ("scorecard", "lightgbm")
    }
    approved = {m: approved_bad_rate(y_te, p["test"][m], thresholds[m]) for m in thresholds}

    quarters = quarterly_report(sc, gb, train, pd.concat([cal, test]), in_time_auc)
    # The plan reports timing of PSI against timing of an AUC fall, whichever way it came out.
    test_q = quarters[quarters["issue_quarter"] >= "2014-Q1"].reset_index(drop=True)
    timing: dict[str, Any] = {}
    for m in ("scorecard", "lightgbm"):
        timing[m] = {
            "first_quarter_score_psi_above_watch": first_quarter(
                quarters, quarters[f"score_psi_{m}"] > C.PSI_WATCH
            ),
            "first_quarter_score_psi_above_act": first_quarter(
                quarters, quarters[f"score_psi_{m}"] > C.PSI_ACT
            ),
            "first_quarter_auc_drop_above_flag": first_quarter(
                quarters, quarters[f"auc_drop_{m}"] > AUC_DROP_FLAG
            ),
            "max_score_psi": float(quarters[f"score_psi_{m}"].max()),
        }
    fpsi_test = feature_psi(sc, train, test)
    top_psi = sorted(fpsi_test.items(), key=lambda kv: -kv[1])[:5]

    metrics: dict[str, Any] = {
        "data": {
            "rows": len(df),
            "train": len(train),
            "in_time_holdout": len(in_time),
            "calibration": len(cal),
            "test": len(test),
            "bad_rate_train": float(train["bad"].mean()),
            "bad_rate_in_time": float(in_time["bad"].mean()),
            "bad_rate_calibration": float(cal["bad"].mean()),
            "bad_rate_test": float(test["bad"].mean()),
            "n_test_quarters": int(test_q["issue_quarter"].nunique()),
        },
        "scorecard": {
            "n_candidate_features": len(sc.bins),
            "n_dropped_low_iv": len(sc.dropped),
            "n_dropped_negative_coefficient": len(sc.sign_dropped),
            "n_kept": len(sc.selected),
            "top_iv": [(c, float(sc.bins[c].iv)) for c in sc.selected[:5]],
        },
        "roc_auc": {
            "in_time": in_time_auc,
            "out_of_time": oot_auc,
            "ci_scorecard": boot["scorecard"],
            "ci_lightgbm": boot["lightgbm"],
            "gap_lightgbm_minus_scorecard_ci": boot["diff"],
            "gap_lightgbm_minus_scorecard": oot_auc["lightgbm"] - oot_auc["scorecard"],
            "drop_in_time_to_out_of_time": drop,
            "n_boot": n_boot,
        },
        "calibration_test": {
            m: {
                "brier": brier(y_te, p["test"][m]),
                "ece": ece(y_te, p["test"][m]),
                "mean_pd": float(p["test"][m].mean()),
            }
            for m in ("scorecard", "lightgbm")
        },
        "approved_at_20pct_decline": {
            "thresholds_from_calibration_vintage": thresholds,
            **approved,
            "all_applicants_bad_rate": float(y_te.mean()),
        },
        "plan_checks": {
            "lightgbm_worth_it_gap_lower_bound_above_flag": bool(
                boot["diff"]["lo"] > AUC_DROP_FLAG
            ),
            "scorecard_holds_up_drop_gap_within_flag": bool(
                drop["scorecard"] - drop["lightgbm"] <= AUC_DROP_FLAG
            ),
            "flag": AUC_DROP_FLAG,
        },
        "monitoring": {
            **timing,
            "test_period_top_feature_psi": [(c, float(v)) for c, v in top_psi],
            "max_feature_psi_any_quarter": float(quarters["max_feature_psi"].max()),
        },
    }
    tables = {
        "quarterly": quarters,
        "vintage_curves": vintage_curves(df),
        "scorecard_table": sc.points_table(),
    }
    return metrics, tables


def write_outputs(metrics: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    C.REPORTS_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    tables["quarterly"].round(5).to_csv(C.REPORTS_DIR / "quarterly_monitoring.csv", index=False)
    tables["vintage_curves"].round(5).to_csv(C.REPORTS_DIR / "vintage_curves.csv")
    tables["scorecard_table"].round(4).to_csv(C.REPORTS_DIR / "scorecard_table.csv", index=False)
    plot_vintage_curves(tables["vintage_curves"], C.FIGURES_DIR / "vintage_curves.png")
    plot_quarterly(
        tables["quarterly"],
        metrics["roc_auc"]["in_time"],
        C.FIGURES_DIR / "quarterly_monitoring.png",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    metrics, tables = run_evaluation(load_clean(), a.n_boot)
    write_outputs(metrics, tables)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
