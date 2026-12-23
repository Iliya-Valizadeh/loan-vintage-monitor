# Reference

Facts to look up: commands, files and settings.

## Make targets

| Target | What it does |
|---|---|
| `make setup` | Installs the pinned packages with `uv` |
| `make lint` | Runs ruff and mypy |
| `make test` | Runs pytest with a coverage report for `src/` |
| `make eval` | Runs the evaluation and writes `reports/metrics.json` |
| `make drift` | Runs the checks from decision 0004 and writes `reports/drift_checks.json` |
| `make demo` | Runs a short demo that needs no downloads or keys |
| `make check-docs` | Runs the claims, readability, writing style, link and README checks |
| `make all` | Runs every step above in order |

## Output files

| File | What it holds |
|---|---|
| `reports/metrics.json` | The headline numbers, read by `CLAIMS.md` |
| `reports/quarterly_monitoring.csv` | One row per issue quarter: [ROC-AUC](glossary.md#roc-auc), score [PSI](glossary.md#psi), input PSI, predicted and observed default rate |
| `reports/vintage_curves.csv` | Share of each issue year's loans charged off, by months on book |
| `reports/scorecard_table.csv` | The scorecard: points for every bin of every kept input |
| `reports/figures/quarterly_monitoring.png` | ROC-AUC, score PSI and predicted against observed default rate by quarter |
| `reports/figures/vintage_curves.png` | The [vintage](glossary.md#vintage) curves |

## Package

| Module | What it does |
|---|---|
| `config.py` | Every fixed choice: dates, [decline rate](glossary.md#decline-rate), scorecard and LightGBM settings |
| `data.py` | Filters the Kaggle file with DuckDB and splits loans by issue date |
| `scorecard.py` | [WoE](glossary.md#woe) binning, [IV](glossary.md#iv), the logistic fit, points scaling and PSI helpers |
| `models.py` | LightGBM with fixed settings |
| `metrics.py` | ROC-AUC with a paired [bootstrap](glossary.md#bootstrap), [Brier score](glossary.md#brier-score), [ECE](glossary.md#ece), approved bad rate |
| `monitor.py` | Quarterly report and vintage curves |
| `plots.py` | The two charts |
| `evaluate.py` | Runs the plan for `make eval` and writes the files above |
| `synthetic.py` | Drifting synthetic loans for the demo and tests |
| `demo.py` | Runs the evaluation on synthetic loans for `make demo` |
