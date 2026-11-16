# 0002: Leave out the lender's own grade and rate

Date: 2026-11-16. Status: accepted.

## Context

LendingClub's file includes its grade, sub-grade, interest rate and instalment. These
come from the lender's own risk model, so using them turns the task into "can I beat the
lender's score", and they would carry that model's own drift into mine.

## Options

- Include them. Gain: higher [ROC-AUC](../glossary.md#roc-auc). Cost: the comparison between a scorecard and
  LightGBM becomes a comparison of how each adds to a third model.
- Leave them out. Gain: both models score from borrower facts alone. Cost: a lower
  ROC-AUC, about 0.64 out of time.

## Decision

Leave them out, and anything recorded after the loan started. The input list is the
`FEATURES` constant in `data.py`, and a test checks that no banned column is in it.

## Consequences

Absolute ROC-AUC is low. The conclusions are about the two models and about monitoring,
not about how well a lender could score. Adding the grade and rate is listed in the plan
as a sensitivity that was not run.
