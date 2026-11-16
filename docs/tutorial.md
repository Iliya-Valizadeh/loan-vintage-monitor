# Tutorial

This page walks you through one full run of loan-vintage-monitor, from a fresh clone to
the demo output. You need `uv`, `make`, and the Python version named in
`pyproject.toml`. `uv` can install that Python for you.

## Step 1: get the code

```bash
git clone https://github.com/Iliya-Valizadeh/loan-vintage-monitor.git
cd loan-vintage-monitor
```

## Step 2: install

```bash
make setup
```

## Step 3: run the demo

```bash
make demo
```

You should see a short report on synthetic loans: the number of training and test
loans, each model's [ROC-AUC](glossary.md#roc-auc) in time and out of time, and the
largest quarterly score [PSI](glossary.md#psi). The first line says the data is
synthetic and the numbers are not the project's results.

The demo makes loans that drift on purpose after 2013. It fits a binned scorecard (the
[baseline](glossary.md#baseline)) and LightGBM on the older loans and scores the newer
ones. It writes no files.

## Step 4: run it on the real data

Download `wordsforthewise/lending-club` from Kaggle and put
`accepted_2007_to_2018Q4.csv.gz` in `data/`. Then:

```bash
uv run python -m loan_vintage_monitor.data
make eval
```

The first command filters the file to a small parquet table. The second writes
`reports/metrics.json`, the monitoring tables and the charts.
