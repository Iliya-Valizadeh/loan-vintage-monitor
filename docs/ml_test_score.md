# ML Test Score self-assessment

This page scores this repo against the ML Test Score, a checklist from
[Breck et al. (Google, 2017)][breck]. Never give a point that the code does not earn.

## In plain words

Google wrote a list of 28 tests for a machine learning system. <!-- not-a-claim -->
A system should pass them before people rely on it.
This page checks this repo against that list. This repo is a research project, not a
live service, so it scores low on purpose and says why.

## How the scoring works

The paper gives each test a score:

- none: the test is not done
- half a point: the test is done by hand, and the result is written down
- one point: the test is automated and runs again on every change

A section's score is the sum of its seven tests. The overall score is the lowest of
the four section scores, so one weak section pulls the whole system down. The paper
reads an overall score of zero as closer to a research project than a production
system.

## What is scored

The pipeline in `src/`: it filters LendingClub loans, fits a [WoE](glossary.md#woe) scorecard and LightGBM
on older vintages, and reports out-of-time results and monitoring tables. The tests are
in `tests/test_pipeline.py` and run on synthetic loans and a tiny fake LendingClub file.

The tests below count as done by hand until CI (continuous integration, the checks
GitHub runs on every push) has run them. Where CI runs a test, it earns one point.
`make eval` needs the Kaggle file, so CI cannot run it, and anything that relies on it
earns half a point at most.

## Summary

| Section | Score out of 7 |
|---|---|
| Features and data | two and a half points |
| Model development | one and a half points |
| Infrastructure | two points |
| Monitoring | none |
| Overall (the lowest section) | 0 |

## Tests for features and data

| # | Test | Score | Evidence or gap |
|---|---|---|---|
| 1 | Feature expectations are captured in a schema | none | The SQL casts types and the tests check columns, but no schema lists allowed ranges |
| 2 | All features are beneficial | half | The scorecard computes the [IV](glossary.md#iv) of every input and drops those under 0.02. LightGBM has no such check |
| 3 | No feature's cost is too much | none | Not measured |
| 4 | Features adhere to meta-level requirements | one | A test checks that no lender-grade or post-origination field is an input (ADR 0002) |
| 5 | The data pipeline has appropriate privacy controls | none | The data is public and has no personal fields kept, but no control is in place |
| 6 | New features can be added quickly | none | Not measured |
| 7 | All input feature code is tested | one | Tests cover the DuckDB filter on a fake file and the scorecard's binning, missing values and unseen levels |

## Tests for model development

| # | Test | Score | Evidence or gap |
|---|---|---|---|
| 1 | Model specs are reviewed and checked in | none | The code is in git, but no second person has reviewed it |
| 2 | Offline and online metrics correlate | none | There is no online use |
| 3 | All hyperparameters have been tuned | none | They were fixed on purpose and never tuned |
| 4 | The impact of model staleness is known | half | The in-time against out-of-time drop and the quarterly report measure it, by `make eval` |
| 5 | A simpler model is not better | half | The scorecard is the simpler model, and the paired [bootstrap](glossary.md#bootstrap) gap says LightGBM is not worth it by the plan's own bar. Run by `make eval` |
| 6 | Model quality is sufficient on important data slices | half | Quarterly slices are reported. No other slice is |
| 7 | The model is tested for considerations of inclusion | none | No group check was run |

## Tests for infrastructure

| # | Test | Score | Evidence or gap |
|---|---|---|---|
| 1 | Training is reproducible | one | Every random step has a fixed seed, and a test runs the evaluation twice and compares the results |
| 2 | Model specs are unit tested | one | Tests check monotone bins, points arithmetic, [PSI](glossary.md#psi) and metrics |
| 3 | The ML pipeline is integration tested | none | One test runs the whole evaluation on synthetic loans, but the real data path is only run by hand |
| 4 | Model quality is validated before serving | none | There is no serving step |
| 5 | The model is debuggable | none | No tool follows one loan through the model step by step. The points table helps for the scorecard only |
| 6 | Models are canaried before serving | none | There is no serving step |
| 7 | Serving models can be rolled back | none | There is no serving step |

## Monitoring tests

| # | Test | Score | Evidence or gap |
|---|---|---|---|
| 1 | Dependency changes result in notification | none | Versions are pinned, but nothing reports new releases |
| 2 | Data invariants hold for inputs | none | No schema check runs on new data |
| 3 | Training and serving are not skewed | none | There is no serving step. The quarterly PSI is a prototype of this |
| 4 | Models are not too stale | none | There is no serving step. The quarterly report is a prototype of this |
| 5 | Models are numerically stable | none | Nothing checks predictions for missing or infinite values |
| 6 | Computing performance has not regressed | none | Speed and memory use are not measured |
| 7 | Prediction quality has not regressed | none | No served data. The quarterly report measures it on past vintages by hand |

[breck]: https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/
