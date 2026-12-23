# loan-vintage-monitor

Out-of-time monitoring of a [WoE](docs/glossary.md#woe) scorecard and LightGBM on LendingClub loans, with [vintage](docs/glossary.md#vintage) bad-rate curves and quarterly [PSI](docs/glossary.md#psi).

Both models were trained on loans issued up to 2012 and scored on 445,596 loans issued in
2014 and 2015. Three findings:

- The simple model is enough. On three split dates, with LightGBM tuned each time, the
  scorecard ranked loans better on two. LightGBM's best gain was 0.0025 of
  [ROC-AUC](docs/glossary.md#roc-auc), under the plan's 0.01 bar.
- The usual default rate test raises too many alarms. A binomial test flagged 10 of 12 quarters. A
  [Vasicek](docs/glossary.md#vasicek-model) test, which lets borrowers' defaults move
  together, flagged none.
- Recalibrating did not fix the scorecard. A lender has to wait 36 months for outcomes,
  so the shift it could have made in time left a bigger average gap: 0.0131 against 0.0105.

| Model | [ROC-AUC](docs/glossary.md#roc-auc) in time | ROC-AUC out of time | 95% [interval](docs/glossary.md#confidence-interval) out of time |
|---|---|---|---|
| Scorecard ([baseline](docs/glossary.md#baseline)) | 0.660 | 0.638 | 0.635 to 0.640 |
| LightGBM | 0.679 | 0.639 | 0.637 to 0.641 |

![Three panels over issue quarters: ROC-AUC, score PSI and predicted against observed default rate](reports/figures/quarterly_monitoring.png)

## In plain words

A lender wants to know if a credit model still works on next year's customers. This
project trains two models on LendingClub loans issued up to 2012, then tests them on
loans issued in 2014 and 2015. It also tracks, quarter by quarter, how the loans and
the scores shift, and how fast each year's loans went bad.

## Try it

The real run needs the Kaggle file `wordsforthewise/lending-club`. Put
`accepted_2007_to_2018Q4.csv.gz` in a `data/` folder. It is not in the repo. These
commands run on synthetic loans and need no download:

```bash
make setup
make demo
make all
```

With the data in place, `make eval` builds the loan table with DuckDB and writes
`reports/`. It takes about seven minutes on a laptop. `make drift` runs the linked default
test, the recalibration and the extra split dates.

## Result

The default rate was 12.6% in the training period and 14.5% in the test period. The
[baseline](docs/glossary.md#baseline) is a binned logistic regression scorecard. The
challenger is LightGBM.

"In time" in the table is a random 20% of the training period that no model saw. The paired gap
between the models out of time is tiny. Its [bootstrap](docs/glossary.md#bootstrap)
interval runs from just below zero to 0.0026. My plan said LightGBM would only be worth
using if the low end of that interval cleared 0.01, so it is not.

The same comparison on two earlier split dates, with LightGBM's settings picked on the last
12 months of each training period:

| Trained up to | Tested on | Scorecard | LightGBM, tuned | Gain and 95% interval |
|---|---|---|---|---|
| 2010 | 2012 and 2013 | 0.619 | 0.614 | -0.0058 (-0.0082 to -0.0036) |
| 2011 | 2013 and 2014 | 0.627 | 0.622 | -0.0044 (-0.0058 to -0.0028) |
| 2012 | 2014 and 2015 | 0.639 | 0.641 | 0.0014 (0.0004 to 0.0024) |

These runs train on every loan in the period, with no in-time holdout, so the last row is
slightly different from the table at the top.

LightGBM lost more going out of time: 0.040 of ROC-AUC against 0.022 for the
scorecard. The scorecard kept 7 of 22 inputs after the [IV](docs/glossary.md#iv) cut and
is a table a reviewer can read line by line.

What to notice in the chart at the top: ROC-AUC is flat across the test quarters. The score
[PSI](docs/glossary.md#psi) stays under the 0.10 watch line, with a peak of 0.070 for
the scorecard and 0.088 for LightGBM. Neither would have raised an alarm. The
[calibration](docs/glossary.md#calibration) did drift. The observed default rate rose
and the predicted rate did not follow. The gap (predicted minus observed) was 0.0153 in
2013-Q4, which is over-prediction, and 0.0187 the other way in 2015-Q4, which is
under-prediction. Individual inputs moved more than the score did: the largest input PSI
in any quarter was 0.275, on loan purpose, FICO and debt-to-income.

Three quarterly checks were added after the first run, so they are not in the plan (see
[decision 0003](docs/decisions/0003-add-quarterly-checks-after-the-first-run.md)). The
shaded bands on the ROC-AUC panel are 95% sampling bands. The median standard error of a
quarter's ROC-AUC is 0.0039 for both models. The median move between two quarters was
0.0050 for the scorecard, a little over one standard error, and the biggest was 0.0147.
A rolling check
compares each quarter with the mean of the four before it. It flagged none of the 8
quarters it could be run on, for either model. A binomial calibration back-test, the kind
used to validate probabilities of default, was amber or red in 10 of 12 quarters for both
models, starting in 2013-Q1.

That test treats every loan as independent. Borrowers share one economy, so their defaults
move together. I added a [Vasicek](docs/glossary.md#vasicek-model) test, the one-factor
model behind bank capital rules, and wrote the plan for it before I ran it
([decision 0004](docs/decisions/0004-allow-for-linked-defaults-and-test-the-fix.md)):

| Test of the scorecard's default rates | Quarters amber or red, out of 12 | Largest score |
|---|---|---|
| Binomial, loans independent | 10 | 6.89 |
| Vasicek, Basel correlation of 0.031 | 0 | 0.57 |
| Vasicek, correlation of 0.0086 fitted on the training years | 0 | 0.96 |

So one bad quarter here is well inside what a shared economy does. The gap still moved the
same way for two years, which a test of one quarter at a time does not see.

I also tried the usual fix, one shift that brings the average prediction back in line. The
shift a lender could have made in time uses loans that are at least 36 months old.

| Scorecard, 2014 and 2015 loans | Average gap by quarter | Bad balance, predicted | Bad balance, real |
|---|---|---|---|
| No shift | 0.0105 | $737.4 million | $795.4 million |
| Shift a lender could have made | 0.0131 | $717.8 million | $795.4 million |
| Hindsight shift, not possible in time | 0.0091 | $739.4 million | $795.4 million |

The old loans had defaulted less, so the shift pushed the scorecard the wrong way. For
LightGBM it helped a little, from 0.0078 to 0.0067. In both cases the lender would have set
aside too little.

At a 20% [decline rate](docs/glossary.md#decline-rate) with the threshold fixed on the
2013 loans, the scorecard declined 20.2% of test loans and the approved ones went bad
12.2% of the time. LightGBM declined 23.1% and its approved loans went bad 12.0% of the
time. Among all test loans the rate was 14.5%. The scorecard's predicted default rates
were closer to the truth ([ECE](docs/glossary.md#ece) 0.0100 against 0.0177).

![Cumulative share of each issue year's loans charged off by months on book](reports/figures/vintage_curves.png)

The [vintage](docs/glossary.md#vintage) curves show that the 2010 loans ended with the
lowest charged-off share (9.59%) and the 2015 loans with 14.71%. The months-on-book
axis is a proxy, explained below.

Every number is in [CLAIMS.md](CLAIMS.md) and comes from `reports/metrics.json` or the
quarterly table.

## How I worked

- Evaluation plan, written before any results: [docs/eval_plan.md](docs/eval_plan.md)
  (commit `26c2635`).
- Decision records: [docs/decisions/](docs/decisions/).
- Monitoring tables: [reports/quarterly_monitoring.csv](reports/quarterly_monitoring.csv)
  and [reports/vintage_curves.csv](reports/vintage_curves.csv).
- How ready it is for production, scored against Breck et al.'s checklist:
  [docs/ml_test_score.md](docs/ml_test_score.md).

## How it works

```mermaid
flowchart LR
    A[LendingClub file] --> B[DuckDB filter] --> C[Split by issue date]
    C --> D[WoE scorecard and LightGBM] --> E[Out-of-time scores]
    E --> F[Quarterly PSI and calibration]
    B --> G[Vintage curves]
```

DuckDB keeps 36-month loans issued by December 2015 that ended Fully Paid, Charged Off
or Default. Loans are split by issue date into train (up to 2012), calibration (2013)
and test (2014 and 2015). The calibration part only sets the decline threshold. A
random slice of the training period is held back to show how much of any drop is time.
LendingClub's own grade and interest rate are left out as inputs. Months on book is the
gap between the issue date and the last payment date, because the file has no
charge-off date.

## What's weak

The full list is in [docs/whats_weak.md](docs/whats_weak.md). The top ones:

1. The label is Charged Off or Default, not 90 days past due. It lags the usual bank
   definition, so every default rate here is later and lower than a bank would see.
2. The 36-month loans only. Later vintages with 60-month terms are not in the sample.
3. ROC-AUC is low in absolute terms (about 0.64), because the lender's own grade and
   rate are excluded. The comparison between models is the finding, not the level.
4. The "AUC dropped" signal fires in the first quarter after training. That mostly
   reflects how different 2007 to 2012 loans are, so the timing check is weak. A rolling
   check added later flagged no quarter, but it cannot say when drift began either.
5. The checks in decision 0004 were planned before they ran, but after the first results
   were known. They test one quarter at a time, so a slow drift can pass them.

## Docs

- Tutorial: [docs/tutorial.md](docs/tutorial.md)
- How-to guides: [docs/how-to/](docs/how-to/)
- Reference: [docs/reference.md](docs/reference.md)
- Explanation: [docs/explanation.md](docs/explanation.md)
- Glossary: [docs/glossary.md](docs/glossary.md)
- Model card: [MODEL_CARD.md](MODEL_CARD.md)
- Changes: [CHANGELOG.md](CHANGELOG.md)

## Repo map

<!-- repo-map:start -->
| Path | What it holds |
|---|---|
| `.github/` | CI workflows and GitHub settings |
| `CLAIMS.md` | Every number in the docs, with its source file and command |
| `data/` | Small data files, or scripts that download the data |
| `docs/` | Evaluation plan, decisions, glossary and the four kinds of docs |
| `Makefile` | One command for each step: setup, lint, test, eval, demo |
| `reports/` | Generated results, including metrics.json |
| `src/` | The package code |
| `tests/` | Unit and data tests |
| `tools/` | Checks for claims, readability, writing style and links |
<!-- repo-map:end -->

## License

MIT. See [LICENSE](LICENSE).
