# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each release matches a
git tag.

## [Unreleased]

### Added

- Project skeleton generated from `ds-project-standard`.
- Per-quarter [ROC-AUC](docs/glossary.md#roc-auc) standard error (DeLong), a binomial
  [calibration](docs/glossary.md#calibration) back-test and a rolling ROC-AUC check, with the AUC band on the chart. Decision 0003 records that they
  came after the first results.
- `make verify`, which reruns the evaluation and compares every number with the
  committed `reports/metrics.json`.
- `tests/test_committed_reports.py`, which checks in CI that the committed reports agree
  with each other.
