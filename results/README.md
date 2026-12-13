# Results

## Files

| File | Rows | Content |
|---|---|---|
| `baseline.csv` | 165 | clean-input reference, one row per trained model |
| `sweep_main.csv` | 99,000 | Experiments A and C, one row per corrupted evaluation |
| `sweep_matched.csv` | 84,000 | Experiment B, one row per corrupted evaluation |
| `training_meta.csv` | 165 | validation error, epochs, training time and conformal factor of each model |
| `environment.json` | | library versions and GPU of the run |
| `normalisation_<dataset>.json` | | training statistics used to standardise the channels |
| `channel_trend_signs.json` | | direction of each channel as a unit approaches failure (+1 rising, -1 falling) |
| `tables/` | | summary tables written by the notebook at the end of the run |
| `derived/` | | files written by the scripts in `analysis/` |

`sweep_main.csv` holds three training scenarios. The scenario `clean` is
Experiment A (45,000 rows). The scenarios `noise0.10` and `noise0.25` are
Experiment C (27,000 rows each).

Row counts follow from the design:

- Experiment A: 5 datasets x 3 architectures x 5 training seeds x 12 faults x 5 severities x 10 injection seeds = 45,000
- Experiment B: per dataset, 3 architectures x 5 training seeds x 5 sizes x 10 injection seeds x (number of channel counts) x 8 fault and direction settings. C-MAPSS has 3 channel counts (72,000 rows for 4 subsets) and the cells have 2 (12,000 rows).
- Experiment C: 2 noise levels x 5 datasets x 3 architectures x 3 training seeds x 12 faults x 5 severities x 10 injection seeds = 54,000

## Columns of the sweeps

| Column | Meaning |
|---|---|
| `dataset` | FD001, FD002, FD003, FD004 (C-MAPSS) or BATT (lithium-ion cells) |
| `scenario` | noise in the training, calibration and test records: `clean`, `noise0.10` or `noise0.25` |
| `model` | architecture: LSTM, CNN or Transformer |
| `train_seed` | training seed of the model, 42 to 46 (42 to 44 in the noisy scenarios) |
| `corruption` | fault code, see `docs/fault_taxonomy.md` |
| `severity` | fault severity, 1 (incipient) to 5 (gross); in `sweep_matched.csv` the index of the RMS size |
| `inj_seed` | realisation of the fault, 0 to 9 |
| `pert_rms` | root mean square change of the input windows, in normalised units |
| `rms` | (`sweep_matched.csv` only) target RMS of the disturbance: 0.05, 0.1, 0.25, 0.5 or 1.0 |
| `n_channels` | (`sweep_matched.csv` only) number of channels affected |
| `direction` | (`sweep_matched.csv` only) `toward_failure`, `away_from_failure`, `mixed`, or `none` for noise |
| `RMSE` | root mean square error of the RUL prediction, in cycles |
| `MAE` | mean absolute error, in cycles |
| `R2` | coefficient of determination |
| `Score` | PHM08 score |
| `PICP` | coverage of the nominal 95% interval |
| `MPIW` | mean width of the interval, in cycles |
| `FalseAlarmRate` | share of healthy units flagged for maintenance |
| `MissRate` | share of due units not flagged |
| `MaintCost` | 10 per false alarm plus 50 per missed alarm |

`baseline.csv` has the same metric columns for clean input, plus `conformal_q`,
the conformal scaling factor of the model. Definitions are in `docs/metrics.md`.

## Derived files

| File | Written by | Content |
|---|---|---|
| `derived/paper_facts.json` | `analysis/paper_numbers.py` | every number quoted in the paper (`F`) and the body of every table (`T`) |
| `derived/supplement_facts.json` | `analysis/paper_numbers.py` | the tables of Supplementary Material S1 |
| `derived/wilcoxon_cmapss.csv` | `analysis/paper_numbers.py` | the 144 paired tests with raw and Holm-adjusted p-values |
| `derived/predictions_lstm.npz` | `analysis/recompute_predictions.py` | predictions of the 25 clean-scenario LSTM models, for the reliability diagrams and prediction plots |

The predictions were recomputed on a CPU from the saved weights, so they differ
slightly from the GPU run behind `baseline.csv`.
