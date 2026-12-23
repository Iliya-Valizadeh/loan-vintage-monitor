# Glossary

Each technical term has a heading and one plain sentence. Link a term to its heading
the first time it appears in each file. `make check-docs` checks this.

## Baseline

A simple method, such as always guessing the most common answer, that a model must
beat to be worth using.

## Bootstrap

A way to see how much a number could change: draw many new samples from the test rows,
with repeats allowed, and compute the number again on each one.

## Brier score

The average squared gap between the predicted chance of default and what happened
(1 for default, 0 for no default). Lower is better.

## Calibration

Whether predicted default rates match the rates actually seen. A model is calibrated if
loans it scores at 5% default about 5% of the time. <!-- not-a-claim -->

## Confidence interval

A range around a measured number that shows how much the number could move if the
test were run again on new data.

## Decline rate

The share of applicants a lender turns away, here the riskiest 20% by score.

## ECE

Expected calibration error: the average gap between predicted and observed default
rates across groups of equal size. Lower is better.

## IV

Information value: how well one input's bins separate defaulters from non-defaulters,
added up over its bins. Near zero means the input tells you little.

## PSI

Population stability index: how much a feature's or a score's distribution has shifted
between two time periods.

## ROC-AUC

The area under the ROC curve: the chance that the model ranks a random defaulter above
a random non-defaulter. 0.5 is no better than a coin flip; 1.0 is perfect. <!-- not-a-claim -->

## Vasicek model

A model where every borrower's chance of default moves with one shared factor, the economy.
Bank capital rules are built on it. A higher correlation means defaults come in waves.

## Vintage

A group of loans issued in the same period, such as one quarter or one year. Vintages
are compared by how fast their loans go bad.

## WoE

Weight of evidence: for one bin of an input, the log of its share of defaulters divided
by its share of non-defaulters. A higher value means a riskier bin.
