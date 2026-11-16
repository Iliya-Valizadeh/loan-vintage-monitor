# 0001: 36-month loans and the default label

Date: 2026-11-16. Status: accepted.

## Context

LendingClub loans run for 36 or 60 months. The file ends in December 2018. A loan only
has a final outcome once its term has ended. The file has a status for each loan but no
payment history and no charge-off date.

## Options

- Use all loans with a final status. Cost: 60-month loans issued after 2013 have not
  ended, so loan term would be tied to issue date.
- Use 36-month loans issued by December 2015 only. Cost: fewer loans and no recent
  vintages. Gain: every loan has ended, and term is the same for all.
- Use a 90 days past due label. Not possible: the file has no payment history.

## Decision

36-month loans issued by December 2015, with Fully Paid as good and Charged Off or
Default as bad. Loans marked "Does not meet the credit policy" are dropped.

## Consequences

The label lags the usual bank definition, so default rates are later and lower than a
bank would see. The test period ends with the 2015 [vintage](../glossary.md#vintage). Any claim about 60-month
loans or later vintages is out of scope.
