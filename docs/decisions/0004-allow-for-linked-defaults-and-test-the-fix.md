# 0004: Allow for linked defaults, test a fix, and vary the split

Date: 2026-12-22. Status: accepted.

## Context

The binomial [calibration](../glossary.md#calibration) test was amber or red in 10 of 12
quarters. It treats loans as independent. Borrowers share one economy, so their defaults
move together and a binomial test calls normal swings an alarm. Two more gaps were open in
`docs/whats_weak.md`. The project showed that predicted default rates drifted too low, but
never tried to fix it. And it used one split date and one LightGBM setting.

This page was committed before any of the code below was run. The older results were known,
so these checks are still not blind in the way the first plan was.

## Decision

### 1. A test that allows linked defaults

Use the one-factor
[Vasicek](../glossary.md#vasicek-model) model that bank capital rules are built on. For a
predicted rate p, an observed rate d and an asset correlation r, the score is
`(sqrt(1 - r) * N^-1(d) - N^-1(p)) / sqrt(r)`. The amber and red levels stay at 1.96 and
3.29. Two values of r are used and both are reported:

- the Basel formula for other retail loans, at the quarter's mean predicted rate
- a value fitted only on the quarterly default rates of the training period, from quarters
  with at least 1,000 loans

### 2. A fix, scored on the 2014 and 2015 loans

Shift every score by one constant so the
mean predicted rate matches a recent group of loans. Three versions:

- no shift
- in time: the group is the last four issue quarters whose 36 months had ended before the
  scoring quarter began. A lender could have done this.
- hindsight: the group is the four quarters just before. Their outcomes were not known yet,
  so this only shows the most that a shift could do.

Each version reports the mean absolute gap by quarter, the [Brier score](../glossary.md#brier-score), and the loan
balance that went bad against the balance the scores predicted, in US dollars.

### 3. More than one split

Train up to the end of 2010, 2011 and 2012. Skip a year, then
test on the next two, as in the first plan. LightGBM is run with the fixed setting and with
a setting picked on the last 12 months of each training period, from leaves of 7, 15 and 31
and smallest leaf sizes of 200 and 1,000. The rule for using LightGBM is the one in the
plan: the low end of the 95% [bootstrap](../glossary.md#bootstrap) interval for its
[ROC-AUC](../glossary.md#roc-auc) gain must be over 0.01.

## Consequences

All results go to `reports/drift_checks.json` whichever way they come out. The Basel
formula is made for one-year default rates and these are three-year ones. The fitted value
also picks up changes in who borrowed, so it is likely too high.
