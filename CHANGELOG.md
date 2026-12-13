# Changelog

## 3.0.0 (December 2026)

This release replaces the results of version 2. All models were trained again,
so every number has changed.

### Added

- A second, independent dataset: lithium-ion cells cycled to end of life.
- Experiment B, the matched-size design: noise, bias and drift at equal RMS, on
  equal numbers of channels and in controlled directions (84,000 evaluations).
- Experiment C: the main sweep repeated with Gaussian noise in the training,
  calibration and test records (54,000 evaluations).
- The fault-to-decision knowledge base with decision-safe severity limits, risk
  classes and a look-up script (`knowledge_base/`, `analysis/build_knowledge_base.py`,
  `analysis/query_knowledge_base.py`).
- The complete pipeline as a resumable Colab notebook, with the source of each
  cell (`benchmark/`). The training and fault-injection code is now public.
- `analysis/verify_claims.py` with 60 checks of the numbers quoted in the paper.
- Figures 1 to 13 of the paper and Figures S1 to S45 of the supplement.

### Changed

- Fault definitions are now fixed in the released injector. Calibration drift is
  a positive ramp on all channels, calibration bias a positive offset on a share
  of the channels, and the three missingness mechanisms share one rate grid of
  5 to 50%. Sampling reduction starts at a factor of 2.
- Result files have a new layout: `baseline.csv`, `sweep_main.csv` and
  `sweep_matched.csv` with a `dataset` and a `scenario` column replace the
  per-subset files of version 2.
- The analysis scripts were rewritten for the new layout.

### Removed

- The version 2 result files, tables and analysis scripts. They remain available
  under the tag `v2.0.0`.

## 2.0.0 (November 2026)

First public release: results of 36,000 corrupted evaluations on C-MAPSS,
processed windows, analysis scripts for all tables and figures.
