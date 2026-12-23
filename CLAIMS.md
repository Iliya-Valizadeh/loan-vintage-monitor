# Claims

Every number in this repo's Markdown files has a row here. Each row says where the
number comes from and which command makes that file. `make check-docs` fails if a
number in the docs has no row, or if a row does not match its source.

Small whole numbers (0 to 10), years, dates and version numbers are skipped. To skip
one line by hand, add the comment `<!-- not-a-claim -->` to it.

| Claim | Value | Source | Command |
|---|---|---|---|
| Loan term kept, in months | 36 | `src/loan_vintage_monitor/config.py` | `make eval` |
| [Bootstrap](docs/glossary.md#bootstrap) resamples | 1,000 | `src/loan_vintage_monitor/config.py` | `make eval` |
| Interval width, and loan terms mentioned in the plan (months), and the label it is not (days past due) | 95%; 60; 90 | `docs/eval_plan.md` | `make eval` |
| [Decline rate](docs/glossary.md#decline-rate); share of the training period held back | 20%; 20% | `src/loan_vintage_monitor/config.py` | `make eval` |
| [ROC-AUC](docs/glossary.md#roc-auc) gap that matters, in the plan | 0.01 | `docs/eval_plan.md` | `make eval` |
| [PSI](docs/glossary.md#psi) watch and act levels | 0.10; 0.25 | `src/loan_vintage_monitor/config.py` | `make eval` |
| Loans in the table; split sizes (train, in-time holdout, [calibration](docs/glossary.md#calibration), test) | 618,584; 58,053; 14,513; 100,422; 445,596 | `reports/metrics.json#data` | `make eval` |
| Bad rate by period (train, test) | 12.6%; 14.5% | `reports/metrics.json#data` | `make eval` |
| Scorecard inputs (candidates, dropped for low [IV](docs/glossary.md#iv), kept) | 22; 15; 7 | `reports/metrics.json#scorecard` | `make eval` |
| Scorecard IV cut; points scale (points at odds; points to double the odds) | 0.02; 600; 50; 20 | `src/loan_vintage_monitor/config.py` | `make eval` |
| [ROC-AUC](docs/glossary.md#roc-auc) in time and out of time, scorecard and LightGBM | 0.660; 0.679; 0.638; 0.639 | `reports/metrics.json#roc_auc` | `make eval` |
| Out-of-time 95% intervals, scorecard then LightGBM | 0.635 to 0.640; 0.637 to 0.641 | `reports/metrics.json#roc_auc` | `make eval` |
| Upper end of the paired gap interval (LightGBM minus scorecard) | 0.0026 | `reports/metrics.json#roc_auc.gap_lightgbm_minus_scorecard_ci` | `make eval` |
| Drop in ROC-AUC from in time to out of time (scorecard, LightGBM) | 0.022; 0.040 | `reports/metrics.json#roc_auc.drop_in_time_to_out_of_time` | `make eval` |
| [Brier score](docs/glossary.md#brier-score) and [ECE](docs/glossary.md#ece) out of time (scorecard, LightGBM) | 0.1202; 0.0100; 0.1208; 0.0177 | `reports/metrics.json#calibration_test` | `make eval` |
| Share declined and bad rate among approved at the 2013 threshold (scorecard, LightGBM) | 20.2%; 12.2%; 23.1%; 12.0% | `reports/metrics.json#approved_at_20pct_decline` | `make eval` |
| Test bad rate, all applicants | 14.5% | `reports/metrics.json#approved_at_20pct_decline.all_applicants_bad_rate` | `make eval` |
| Peak quarterly score [PSI](docs/glossary.md#psi) (scorecard, LightGBM) | 0.070; 0.088 | `reports/metrics.json#monitoring` | `make eval` |
| Largest input PSI in any quarter | 0.275 | `reports/metrics.json#monitoring.max_feature_psi_any_quarter` | `make eval` |
| Calibration gap, predicted minus observed (scorecard, 2013-Q4; scorecard, 2015-Q4) | 0.0153; 0.0187 | `reports/quarterly_monitoring.csv` | `make eval` |
| Final charged-off share by issue year (2010, 2015) | 9.59%; 14.71% | `reports/vintage_curves.csv` | `make eval` |
| ROC-AUC for the whole test period, rounded (used in the model card caveats) | 0.64 | `reports/metrics.json#roc_auc.out_of_time` | `make eval` |
| Quarterly checks added after the first run: ROC-AUC drop that matters, rolling window (quarters), calibration z levels (amber, red) | 0.01; 4; 1.96; 3.29 | `src/loan_vintage_monitor/config.py` | `make eval` |
| Calibration back-test: quarters amber or red (scorecard, LightGBM), out of quarters | 10; 10; 12 | `reports/metrics.json#monitoring.quarterly_checks` | `make eval` |
| Rolling ROC-AUC check: quarters it could be run on, quarters flagged (both models) | 8; 0 | `reports/metrics.json#monitoring.quarterly_checks` | `make eval` |
| Median standard error of a quarter's ROC-AUC (scorecard, LightGBM) | 0.0039; 0.0039 | `reports/metrics.json#monitoring.quarterly_checks` | `make eval` |
| Largest change in ROC-AUC between two quarters (scorecard, LightGBM) | 0.0147; 0.0145 | `reports/metrics.json#monitoring.quarterly_checks` | `make eval` |
| Median change in ROC-AUC between two quarters (scorecard, LightGBM) | 0.0050; 0.0035 | `reports/metrics.json#monitoring.quarterly_checks` | `make eval` |
| Linked default test: correlation (Basel at the first quarter, fitted), training quarters used | 0.031; 0.0086; 14 | `reports/drift_checks.json#correlation` | `make drift` |
| Linked default test, scorecard: quarters amber or red (Basel, fitted), out of quarters; largest score (Basel, fitted) | 0; 0; 12; 0.57; 0.96 | `reports/drift_checks.json#linked_default_test.scorecard` | `make drift` |
| Linked default test, LightGBM: quarters amber or red (Basel, fitted), largest score (Basel, fitted) | 0; 0; 0.34; -0.77 | `reports/drift_checks.json#linked_default_test.lightgbm` | `make drift` |
| Largest binomial score, scorecard | 6.89 | `reports/quarterly_monitoring.csv` | `make drift` |
| Recalibration, scorecard: average gap by quarter (no shift, in time, hindsight) | 0.0105; 0.0131; 0.0091 | `reports/drift_checks.json#recalibration.scorecard` | `make drift` |
| Recalibration, LightGBM: average gap by quarter (no shift, in time, hindsight) | 0.0078; 0.0067; 0.0073 | `reports/drift_checks.json#recalibration.lightgbm` | `make drift` |
| Balance of loans that went bad, 2014 and 2015: real; predicted by the scorecard (no shift, in time, hindsight), in US dollars | $795.4 million; $737.4 million; $717.8 million; $739.4 million | `reports/drift_checks.json#recalibration.scorecard` | `make drift` |
| Split at 2010: ROC-AUC (scorecard, LightGBM tuned), tuned gain and interval | 0.619; 0.614; -0.0058; -0.0082; -0.0036 | `reports/drift_checks.json#splits.2010` | `make drift` |
| Split at 2011: ROC-AUC (scorecard, LightGBM tuned), tuned gain and interval | 0.627; 0.622; -0.0044; -0.0058; -0.0028 | `reports/drift_checks.json#splits.2011` | `make drift` |
| Split at 2012: ROC-AUC (scorecard, LightGBM tuned), tuned gain and interval; gain with the fixed setting | 0.639; 0.641; 0.0014; 0.0004; 0.0024; 0.0025 | `reports/drift_checks.json#splits.2012` | `make drift` |
| Settings tried for LightGBM: leaves; smallest leaf size | 7; 15; 31; 200; 1,000 | `src/loan_vintage_monitor/drift_checks.py` | `make drift` |

Example row, for the format only:
`| Test AUC | 0.58 (0.55 to 0.61) | reports/metrics.json#auc | make eval |`
