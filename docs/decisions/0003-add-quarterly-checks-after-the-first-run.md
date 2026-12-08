# 0003: Add quarterly checks after the first run

Date: 2026-12-08. Status: accepted.

## Context

The first run reported the "AUC fell" timing against the in-time holdout, a
[calibration](../glossary.md#calibration) gap with no test, and
[ROC-AUC](../glossary.md#roc-auc) per quarter with no sampling error. The first of these says
"fell at once", which says nothing about when drift began. The other two leave a reader
unable to tell a real move from noise. The evaluation plan was written before any results, so
anything added now was chosen after seeing them.

## Options

- Leave it. Gain: nothing in the plan changes after the fact. Cost: three known gaps stay
  open in `docs/whats_weak.md` with an easy fix.
- Add checks and tune their thresholds until they look useful. Cost: the thresholds fit
  the test vintages, which is the thing this project exists to avoid.
- Add checks with standard thresholds that were not tuned, label them as post-hoc, and
  report them whichever way they come out. Cost: they cannot count as pre-registered.

## Decision

Take the third option. Each quarter now has:

- A DeLong standard error for its ROC-AUC. It is exact for the sample and needs no
  tuning. A test compares it with a [bootstrap](../glossary.md#bootstrap).
- A binomial z-score of predicted against observed default rate, as in PD back-testing.
  Green is under 1.96, amber is 1.96 to 3.29 and red is over 3.29 (`Z_AMBER`, `Z_RED` in
  `config.py`).
- A rolling ROC-AUC check: each quarter against the mean of the four before it. It is
  flagged only when the drop is over the plan's 0.01 and over 1.96 standard errors.

The plan file `docs/eval_plan.md` is not edited, so its commit stays the record of what
was set before any result. The new settings sit in `config.py` under a comment that says
they came later.

## Consequences

The results of these checks, including that the calibration test is red in most quarters,
are in `reports/metrics.json` under `monitoring.quarterly_checks` and in the README.
None of the three thresholds was validated on other data. The calibration test treats
loans as independent, so it overstates how surprising a gap is.
