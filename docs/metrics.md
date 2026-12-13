# Metrics

All metrics are computed on the test units of one dataset, for one trained
model and one input condition. Let `y` be the true RUL and `yhat` the
prediction, both in cycles and capped at 125. The reference implementation is
cell 7 of the notebook (`benchmark/cells/c07_eval.py`).

## Accuracy

| Metric | Definition |
|---|---|
| RMSE | square root of the mean squared error |
| MAE | mean absolute error |
| R2 | coefficient of determination |
| PHM08 score | sum over units of `exp(-d/13) - 1` if `d < 0`, else `exp(d/10) - 1`, with `d = yhat - y` |

The PHM08 score penalises late predictions (`d > 0`) more than early ones.

## Prediction intervals

The predictive mean and standard deviation come from 30 Monte Carlo dropout
passes. Split-conformal calibration scales the standard deviation by a factor
`q` fitted on the validation windows, so that the interval
`[mean - q * sd, mean + q * sd]` has nominal coverage 0.95. The factor of each
model is stored in `results/training_meta.csv`.

| Metric | Definition |
|---|---|
| PICP | share of test units whose true RUL lies inside the interval |
| MPIW | mean width of the interval, in cycles |

## Maintenance decisions

A threshold policy triggers maintenance when the predicted RUL is 30 cycles or
less. A unit is due for maintenance when its true RUL is 30 cycles or less.

| Metric | Definition |
|---|---|
| False-alarm rate (FAR) | flagged healthy units / all healthy units |
| Missed-alarm rate (MR) | unflagged due units / all due units |
| Maintenance cost | `10 * false alarms + 50 * missed alarms` |

Cost ratios in the paper divide the mean cost under a fault by the mean cost on
clean input. They rank the faults and do not represent money.

## Corruption Robustness Index (CRI)

For one dataset, training scenario and architecture, the mean RMSE under a fault
is divided by the mean RMSE on clean input. The mean runs over training seeds,
severities and injection seeds, unless one severity is selected. Pooled values
average this ratio over datasets and architectures. A value of 1 means that the
fault leaves RMSE unchanged.

## Size of the disturbance

The column `pert_rms` holds the root mean square difference between the
corrupted and the clean windows, in normalised units. It allows faults of
different kinds to be compared by the size of the change they make to the input.

## Decision-safe limit and risk class

Coverage, false-alarm rate and missed-alarm rate are pooled over architectures,
training seeds and injection seeds (for C-MAPSS also over the four subsets). A
severity level of a fault is decision-safe when all three conditions hold for a
tolerance `delta`:

```
PICP_clean - PICP <= delta
FAR - FAR_clean  <= delta
MR - MR_clean    <= delta
```

The decision-safe limit of a fault is the highest tested level that is
decision-safe together with every lower level. A limit of 0 means that level 1
already breaks a condition. The paper uses `delta = 0.05` and reports
`delta = 0.10` as a sensitivity check.

| Risk class | Limit at `delta = 0.05` |
|---|---|
| I | 0 |
| II | 1 to 3 |
| III | 4 or 5 |

Maintenance cost is not part of the definition, because a pessimistic fault can
lower the cost while the intervals have already failed.

## Statistical tests

Architectures are compared with two-sided Wilcoxon signed-rank tests on RMSE at
severity 3. Observations are paired by training seed and injection seed, which
gives 50 pairs per test. With 4 C-MAPSS subsets, 12 faults and 3 pairs of
architectures there are 144 tests, reported with and without a Holm correction
(`results/derived/wilcoxon_cmapss.csv`). Agreement of the fault rankings is
measured with Kendall's coefficient of concordance.
