# Model card: loan-vintage-monitor

Short form of the model card from Mitchell et al., "Model Cards for Model Reporting"
(https://arxiv.org/abs/1810.03993). Every number here needs a row in
[CLAIMS.md](CLAIMS.md).

## Model details

Two models score the chance that a LendingClub loan ends Charged Off or Default. One is
a logistic regression on weight-of-evidence ([WoE](docs/glossary.md#woe)) bins, scaled to
points (600 points at 50 to 1 good to bad odds, 20 points to double the odds). The other
is LightGBM with fixed settings. I built both, version 0.1.0, MIT license. The code is in
`src/loan_vintage_monitor/`.

## Intended use

This is a portfolio project that shows out-of-time validation and monitoring. It is not
for real lending, pricing or collections. It uses a US lender's public data and a label
that is not a bank's default definition.

## Factors

Results can differ by issue date. That is the point of the project, so the main report
splits by issue quarter. Groups such as age, sex or region are not reported. The inputs
include state, which can act as a proxy for protected groups, and no fairness check was
run.

## Metrics

[ROC-AUC](docs/glossary.md#roc-auc) with a 95% [bootstrap](docs/glossary.md#bootstrap) interval, plus the
[Brier score](docs/glossary.md#brier-score), [ECE](docs/glossary.md#ece), the default
rate among approved loans at a 20% [decline rate](docs/glossary.md#decline-rate), and quarterly
[PSI](docs/glossary.md#psi). The plan, written first, is in
[docs/eval_plan.md](docs/eval_plan.md).

## Evaluation data

445,596 loans issued from January 2014 to December 2015, 36 months, all ended by the end
of 2018. No model saw them. The decline threshold was set on 100,422 loans issued in
2013, never on the test loans.

## Training data

58,053 loans issued up to the end of 2012. A further 14,513 loans from the same period
were held back as an in-time check. Inputs are application-time fields only.
LendingClub's grade, sub-grade, interest rate and instalment are excluded.

## Results

| Metric | Scorecard | LightGBM |
|---|---|---|
| ROC-AUC out of time | 0.638 (0.635 to 0.640) | 0.639 (0.637 to 0.641) |
| ROC-AUC in time | 0.660 | 0.679 |
| Brier score out of time | 0.1202 | 0.1208 |
| ECE out of time | 0.0100 | 0.0177 |
| Share declined at the 2013 threshold | 20.2% | 23.1% |
| Default rate among approved loans | 12.2% | 12.0% |

The observed default rate was 14.5% on the test loans. The gap between the models in
ROC-AUC is within noise. The gap is only worth acting on if its interval clears 0.01,
and it does not.

## Ethical considerations

A wrong score could cause a real borrower to be declined or priced too high. Both models
under-predict defaults in the last test quarters, because default rates rose and the
predictions did not follow. No group-level check was run, and state is an input.

## Caveats and recommendations

The full list is in [docs/whats_weak.md](docs/whats_weak.md). The main ones are the
charge-off label, one split date and a small training period.

If a model like this were run for real, I would check score PSI, the gap between mean
predicted and observed default rate, and ROC-AUC on each matured [vintage](docs/glossary.md#vintage). In this data
the [calibration](docs/glossary.md#calibration) gap grew while score PSI stayed under the 0.10 watch level, so a PSI
rule alone would have missed the drift. A binomial calibration back-test was amber
or red in 10 of 12 quarters, including the first, so it would have been too loud. No one
rule worked alone.
