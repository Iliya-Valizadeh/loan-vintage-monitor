# Explanation

Background and reasons. This page says why the project works the way it does. The
tutorial and how-to guides say what to type.

## Why this approach

A random split hides the biggest risk in credit modelling: the future does not look like
the past. My earlier credit-risk-scorecard project had no dates, so it could only split
at random. LendingClub's file has an issue date for every loan, so here the models learn
from old vintages and are judged on newer ones, as a lender would use them.

Monitoring needs outcomes to arrive, so I used only 36-month loans whose term has ended.
Each quarter of loans can then be compared with the training period on three things:
how the score is spread ([PSI](glossary.md#psi)), whether predicted default rates match what happened, and
how each year's loans went bad over time ([vintage](glossary.md#vintage) curves).

The scorecard is the [baseline](glossary.md#baseline) because banks use it: every input is binned, every bin has
a points value, and a reviewer can read the table. LightGBM is the challenger. See
[the evaluation plan](eval_plan.md) for what counted as a win before any result was seen.

## Choices and their costs

- [36-month loans only](decisions/0001-36-month-loans-and-the-default-label.md). It keeps
  the loan term from being tied to the issue date. It drops later vintages.
- [Leave out LendingClub's grade and rate](decisions/0002-leave-out-the-lenders-own-grade-and-rate.md).
  It makes the models do the scoring themselves. It lowers [ROC-AUC](glossary.md#roc-auc).
- Fixed settings, no tuning. It keeps the test loans clean. It may leave LightGBM
  short of what a tuned model would reach.
