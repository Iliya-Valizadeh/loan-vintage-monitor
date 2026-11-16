"""Load the LendingClub accepted-loans file into a small table of application-time inputs.

DuckDB reads the compressed CSV in a stream and writes a parquet file, so the 2.3 million
row file never has to fit in memory as a pandas frame.

Inputs are limited to what the lender knew at application. LendingClub's own grade,
sub-grade, interest rate and instalment are left out because they are its risk model's
output. `last_pymnt_d` is read only to build the months-on-book proxy for the vintage
curves. It is never a model input.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import config as C

NUMERIC = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "pub_rec_bankruptcies",
    "credit_history_months",
    "loan_to_income",
]
CATEGORICAL = ["emp_length", "home_ownership", "verification_status", "purpose", "addr_state"]
FEATURES = NUMERIC + CATEGORICAL
KEEP = ["issue_d", "issue_q", "bad", "months_on_book"]

_SQL = """
WITH raw AS (
    SELECT
        trim(term) AS term,
        loan_status,
        strptime(issue_d, '%b-%Y')::DATE AS issue_d,
        strptime(last_pymnt_d, '%b-%Y')::DATE AS last_pymnt_d,
        strptime(earliest_cr_line, '%b-%Y')::DATE AS earliest_cr_line,
        TRY_CAST(loan_amnt AS DOUBLE) AS loan_amnt,
        TRY_CAST(annual_inc AS DOUBLE) AS annual_inc,
        TRY_CAST(dti AS DOUBLE) AS dti,
        (TRY_CAST(fico_range_low AS DOUBLE) + TRY_CAST(fico_range_high AS DOUBLE)) / 2 AS fico,
        TRY_CAST(delinq_2yrs AS DOUBLE) AS delinq_2yrs,
        TRY_CAST(inq_last_6mths AS DOUBLE) AS inq_last_6mths,
        TRY_CAST(mths_since_last_delinq AS DOUBLE) AS mths_since_last_delinq,
        TRY_CAST(mths_since_last_record AS DOUBLE) AS mths_since_last_record,
        TRY_CAST(open_acc AS DOUBLE) AS open_acc,
        TRY_CAST(pub_rec AS DOUBLE) AS pub_rec,
        TRY_CAST(revol_bal AS DOUBLE) AS revol_bal,
        TRY_CAST(replace(revol_util, '%', '') AS DOUBLE) AS revol_util,
        TRY_CAST(total_acc AS DOUBLE) AS total_acc,
        TRY_CAST(collections_12_mths_ex_med AS DOUBLE) AS collections_12_mths_ex_med,
        TRY_CAST(pub_rec_bankruptcies AS DOUBLE) AS pub_rec_bankruptcies,
        emp_length, home_ownership, verification_status, purpose, addr_state
    FROM read_csv('{src}', header = true, all_varchar = true, ignore_errors = true)
)
SELECT
    issue_d,
    date_trunc('quarter', issue_d)::DATE AS issue_q,
    CASE WHEN loan_status IN ({bad}) THEN 1 ELSE 0 END AS bad,
    date_diff('month', issue_d, last_pymnt_d) AS months_on_book,
    date_diff('month', earliest_cr_line, issue_d) AS credit_history_months,
    loan_amnt / NULLIF(annual_inc, 0) AS loan_to_income,
    loan_amnt, annual_inc, dti, fico, delinq_2yrs, inq_last_6mths, mths_since_last_delinq,
    mths_since_last_record, open_acc, pub_rec, revol_bal, revol_util, total_acc,
    collections_12_mths_ex_med, pub_rec_bankruptcies,
    emp_length, home_ownership, verification_status, purpose, addr_state
FROM raw
WHERE term = '{term} months'
  AND loan_status IN ({bad}, {good})
  AND issue_d <= DATE '{last_issue}'
"""


def _quote(values: tuple[str, ...]) -> str:
    return ", ".join("'" + v + "'" for v in values)


def build_clean_file(src: Path = C.RAW_FILE, dest: Path = C.CLEAN_FILE) -> int:
    """Filter the raw file to the population in docs/eval_plan.md. Returns the row count."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sql = _SQL.format(
        src=str(src).replace("\\", "/"),
        bad=_quote(C.BAD_STATUSES),
        good=_quote(C.GOOD_STATUSES),
        term=C.TERM_MONTHS,
        last_issue=C.LAST_ISSUE,
    )
    con = duckdb.connect()
    try:
        con.execute(f"COPY ({sql}) TO '{str(dest).replace(chr(92), '/')}' (FORMAT PARQUET)")
        row = con.execute(f"SELECT count(*) FROM read_parquet('{str(dest).replace(chr(92), '/')}')")
        return int(row.fetchone()[0])  # type: ignore[index]
    finally:
        con.close()


def load_clean(path: Path = C.CLEAN_FILE) -> pd.DataFrame:
    """Read the filtered table. About half a million rows of 25 columns."""
    con = duckdb.connect()
    try:
        df = con.execute(f"SELECT * FROM read_parquet('{str(path).replace(chr(92), '/')}')").df()
    finally:
        con.close()
    df["issue_d"] = pd.to_datetime(df["issue_d"])
    df["issue_q"] = pd.to_datetime(df["issue_q"])
    return df


def split_by_date(df: pd.DataFrame, seed: int = C.SEED) -> dict[str, pd.DataFrame]:
    """Out-of-time split by issue date, plus a random in-time holdout of the train period.

    Returns train, in_time (held out, never fitted on), calibration and test.
    """
    train_period = df[df["issue_d"] <= pd.Timestamp(C.TRAIN_END)]
    in_time = train_period.sample(frac=C.IN_TIME_HOLDOUT, random_state=seed)
    train = train_period.drop(index=in_time.index)
    cal = df[
        (df["issue_d"] > pd.Timestamp(C.TRAIN_END)) & (df["issue_d"] <= pd.Timestamp(C.CAL_END))
    ]
    test = df[df["issue_d"] > pd.Timestamp(C.CAL_END)]
    return {"train": train, "in_time": in_time, "calibration": cal, "test": test}


if __name__ == "__main__":
    n = build_clean_file()
    print(f"wrote {C.CLEAN_FILE} with {n:,} rows")
