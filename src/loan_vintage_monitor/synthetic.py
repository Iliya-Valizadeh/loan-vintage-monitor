"""Synthetic loans with the same columns as the real table, for `make demo` and the tests.

The default rate and one input's effect both drift upward after 2013, so the out-of-time
checks have something to find. The numbers it produces say nothing about LendingClub.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC


def make_loans(n: int = 30000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2009-01-01", "2015-12-01", freq="MS")
    weights = np.linspace(1.0, 6.0, len(months))
    issue_d = pd.DatetimeIndex(rng.choice(months, size=n, p=weights / weights.sum()))
    late = np.asarray(issue_d >= pd.Timestamp("2014-01-01")).astype(float)

    fico = rng.normal(700 - 10 * late, 30, n).clip(620, 840)
    dti = rng.gamma(4.0, 4.5, n).clip(0, 45)
    annual_inc = rng.lognormal(11.0, 0.5, n)
    loan_amnt = rng.choice([5000, 8000, 10000, 15000, 20000, 28000], n).astype(float)
    purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "small_business", "other"],
        n,
        p=[0.5, 0.2, 0.1, 0.05, 0.15],
    )
    logit = (
        -1.9
        - 0.025 * (fico - 700)
        + (0.02 + 0.015 * late) * (dti - 18)
        + 0.5 * (purpose == "small_business")
        + 0.25 * late
    )
    bad = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    emp_length = pd.Series(
        rng.choice(["< 1 year", "1 year", "5 years", "10+ years"], n), dtype="object"
    ).mask(rng.random(n) < 0.2, None)

    df = pd.DataFrame(
        {
            "issue_d": issue_d,
            "bad": bad,
            "months_on_book": np.where(bad == 1, rng.integers(3, 30, n), 36),
            "loan_amnt": loan_amnt,
            "annual_inc": annual_inc,
            "dti": dti,
            "fico": fico,
            "delinq_2yrs": rng.poisson(0.3, n).astype(float),
            "inq_last_6mths": rng.poisson(0.8, n).astype(float),
            "mths_since_last_delinq": np.where(rng.random(n) < 0.5, np.nan, rng.integers(1, 90, n)),
            "mths_since_last_record": np.where(
                rng.random(n) < 0.85, np.nan, rng.integers(1, 100, n)
            ),
            "open_acc": rng.poisson(10, n).astype(float),
            "pub_rec": rng.poisson(0.1, n).astype(float),
            "revol_bal": rng.lognormal(9.3, 1.0, n),
            "revol_util": rng.uniform(0, 100, n),
            "total_acc": rng.poisson(24, n).astype(float),
            "collections_12_mths_ex_med": np.zeros(n),
            "pub_rec_bankruptcies": rng.poisson(0.05, n).astype(float),
            "credit_history_months": rng.integers(48, 400, n).astype(float),
            "emp_length": emp_length,
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.45, 0.45, 0.1]),
            "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n),
            "purpose": purpose,
            "addr_state": rng.choice(["CA", "NY", "TX", "FL", "IL", "NJ", "PA", "OH"], n),
        }
    )
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"]
    df["issue_q"] = df["issue_d"].dt.to_period("Q").dt.to_timestamp()
    assert set(NUMERIC + CATEGORICAL) <= set(df.columns)
    return df
