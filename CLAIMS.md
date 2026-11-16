# Claims

Every number in this repo's Markdown files has a row here. Each row says where the
number comes from and which command makes that file. `make check-docs` fails if a
number in the docs has no row, or if a row does not match its source.

Small whole numbers (0 to 10), years, dates and version numbers are skipped. To skip
one line by hand, add the comment `<!-- not-a-claim -->` to it.

| Claim | Value | Source | Command |
|---|---|---|---|
| Loan term kept, in months | 36 | `src/loan_vintage_monitor/config.py` | `make eval` |
| Bootstrap resamples | 1,000 | `src/loan_vintage_monitor/config.py` | `make eval` |
| Interval width, and loan terms mentioned in the plan (months), and the label it is not (days past due) | 95%; 60; 90 | `docs/eval_plan.md` | `make eval` |
| Decline rate; share of the training period held back | 20%; 20% | `src/loan_vintage_monitor/config.py` | `make eval` |
| ROC-AUC gap that matters, in the plan | 0.01 | `docs/eval_plan.md` | `make eval` |
| PSI watch and act levels | 0.10; 0.25 | `src/loan_vintage_monitor/config.py` | `make eval` |

Example row, for the format only:
`| Test AUC | 0.58 (0.55 to 0.61) | reports/metrics.json#auc | make eval |`
