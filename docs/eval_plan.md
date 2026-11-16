# Evaluation plan

Written and committed before any model was run or any result was looked at. I have only
counted loans by status and term to decide the population below.

## Question

If a binned scorecard and a LightGBM model are trained on older LendingClub loans and
scored on newer ones, which holds up better, and would simple monitoring ([PSI](glossary.md#psi), a
[calibration](glossary.md#calibration) check and [vintage](glossary.md#vintage) curves) have shown the change in time?

This is the question my earlier credit-risk-scorecard project could not ask. Its data has
no dates, so it split at random.

## Data and split

The data is the accepted-loans file of the Kaggle dataset `wordsforthewise/lending-club`
(loans from 2007 to the end of 2018).

Population, fixed now:

- 36-month loans only. Mixing 36 and 60 month loans would tie loan term to issue date,
  because 60 month loans issued after 2013 have not ended.
- Issued by December 2015, so every loan's term has ended by the end of 2018, the last
  month in the file.
- Status is Fully Paid, Charged Off or Default. Loans marked "Does not meet the credit
  policy" are dropped, since they were approved under a different policy.
- Bad means Charged Off or Default. This is not a 90 days past due definition.
  LendingClub charges a loan off well after that point, so this label lags the usual
  bank one.

Split by issue date, never at random across time:

| Part | Issued | Used for |
|---|---|---|
| Train | up to the end of 2012 | fitting the bins, the scorecard and LightGBM |
| Calibration | 2013 | the decline threshold and any calibrator |
| Out-of-time test | January 2014 to December 2015 | every reported number |

I also hold back a random 20% of the training period, never used for fitting. It shows
how much of any drop comes from time and how much from ordinary sampling.

Inputs are limited to what the lender knew at application. LendingClub's own grade,
sub-grade, interest rate and instalment are excluded, because they are the output of its
own risk model. Anything recorded after the loan started (payments, recoveries, last
FICO pull) is excluded.

## Main metric

[ROC-AUC](glossary.md#roc-auc) on the out-of-time test part, with a 95%
[bootstrap](glossary.md#bootstrap) interval from 1,000 resamples of the test rows. The
paired gap between the two models comes from the same resamples.

Secondary:

- [Brier score](glossary.md#brier-score) and [ECE](glossary.md#ece) on the test part.
- The bad rate among approved applicants when the riskiest 20% are declined, with the
  threshold set on the calibration vintage and applied unchanged to the test part.
- ROC-AUC for each test quarter.
- The same ROC-AUC on the in-time holdout, next to the out-of-time one.

## Baseline

The binned ([WoE](glossary.md#woe)) logistic regression scorecard is the [baseline](glossary.md#baseline).
LightGBM is the challenger. Settings for both are in `src/loan_vintage_monitor/config.py`
and were fixed before the first run. Neither is tuned on the test part.

## Monitoring report

Reference is the training period. For each issue quarter after it:

- [PSI](glossary.md#psi) of the score, with decile cuts taken from the training period.
- PSI of each scorecard input, using the scorecard's own bins.
- Mean predicted default rate against the observed default rate.

Vintage curves show, for each issue year, the cumulative share of loans charged off by
months on book. LendingClub gives no charge-off date, so months on book is the gap
between the issue date and the last payment date. That is a proxy and the report says so.

A PSI of 0.10 means watch and 0.25 means act. These are common starting points, not
values validated on this data.

## What counts as success

- LightGBM is worth using over the scorecard only if the lower end of the paired gap
  interval is above 0.01 ROC-AUC on the out-of-time test part. A smaller gap is not
  worth the loss of a points table a reviewer can read.
- The scorecard "holds up" if its drop from in-time to out-of-time ROC-AUC is no more
  than 0.01 larger than LightGBM's.
- I will report whether PSI crossed 0.10 before or after ROC-AUC fell, whichever way it
  came out. I am not expecting one answer.

## What would change the conclusion

- A different cut date for the split (end of 2013 or end of 2014).
- Adding LendingClub's grade and interest rate as inputs.
- Adding 60 month loans issued up to 2013.
- A 90 days past due label, if the data allowed it. It does not.
- Tuning LightGBM or the scorecard bins, which this plan does not do.

## Changes to this plan

None yet.
