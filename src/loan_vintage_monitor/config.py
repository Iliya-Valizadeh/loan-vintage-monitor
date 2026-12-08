"""Fixed choices for the project. They were set in docs/eval_plan.md before any model was
run, and they are not tuned on the test vintages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_DIR = ROOT / "data"  # holds the Kaggle file; never committed
RAW_FILE = DATA_DIR / "accepted_2007_to_2018Q4.csv.gz"
CLEAN_FILE = DATA_DIR / "loans_clean.parquet"

SEED = 42

# Population: 36-month loans whose term has ended by the last month in the file.
TERM_MONTHS = 36
LAST_ISSUE = "2015-12-01"
BAD_STATUSES = ("Charged Off", "Default")
GOOD_STATUSES = ("Fully Paid",)

# Out-of-time split by issue date.
TRAIN_END = "2012-12-31"
CAL_END = "2013-12-31"  # calibration vintage: threshold and calibrator only
# Test: issued 2014-01-01 to 2015-12-01.
IN_TIME_HOLDOUT = 0.20  # random share of the training period held back, for comparison

DECLINE_RATE = 0.20
N_BOOT = 1000

# Scorecard.
MIN_IV = 0.02
MAX_BINS = 20
MIN_BIN_SHARE = 0.03
MIN_LEVEL_SHARE = 0.01
PDO = 20.0
BASE_SCORE = 600.0
BASE_ODDS = 50.0  # good:bad

# LightGBM, fixed before the first run.
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 200,
    "colsample_bytree": 0.8,
}

# Monitoring thresholds (common starting points, not validated here).
PSI_WATCH = 0.10
PSI_ACT = 0.25

# A smaller ROC-AUC gap or drop than this is not material. It comes from docs/eval_plan.md.
AUC_DROP_FLAG = 0.01

# Quarterly checks added after the first run, so they are NOT in the plan and were not set
# blind. They are standard sampling-error bounds, not tuned on the test vintages.
ROLLING_WINDOW = 4  # compare each quarter with the mean ROC-AUC of the four before it
Z_AMBER = 1.96  # two-sided 95%
Z_RED = 3.29  # two-sided 99.9%
