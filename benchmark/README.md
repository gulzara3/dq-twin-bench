# Benchmark code

`DQ_Twin_Bench_v3.ipynb` is the complete pipeline that produced the files in
`results/`: data download with checksum verification, preprocessing, model
training, conformal calibration, the fault injector, the three experiments and
the summary tables.

## How to run

1. Open the notebook in Google Colab and select a GPU runtime.
2. Choose `Runtime > Run all` and allow access to Google Drive when asked.
3. When the last cell finishes, the results archive is downloaded. It is also
   kept in `MyDrive/DQ_Twin_Bench_v3/`.

Every trained model and every finished part of an experiment is stored on Drive
and skipped on the next run, so the notebook can be resumed after a disconnect
with `Runtime > Run all`. Do not change `CFG` after the first run: a run can only
be resumed with the settings it was started with.

All models are trained again, so the numbers will be close to the released ones
but not identical. The released run used the library versions in
`results/environment.json`.

## Cells

The notebook is built from the files in `cells/` with
`python benchmark/build_nb.py benchmark/DQ_Twin_Bench_v3.ipynb` (which needs
`nbformat`). The files are notebook cells: they run in order and share one
namespace, so they are not importable modules.

| File | Content |
|---|---|
| `c01_setup.py` | Drive, configuration (`CFG`), resume logic, seeds |
| `c02_cmapss.py` | C-MAPSS download, SHA-256 check, preprocessing |
| `c03_battery.py` | lithium-ion cells: download and preprocessing |
| `c04_models.py` | LSTM, 1D-CNN and Transformer definitions |
| `c05_train.py` | training with early stopping, Monte Carlo dropout, split-conformal calibration |
| `c06_faults.py` | the twelve fault operators, their severity grids and the matched-size design |
| `c07_eval.py` | accuracy, interval and decision metrics; the sweep loop |
| `c08_main.py` | Experiment A: main sweep |
| `c09_matched.py` | Experiment B: value faults at matched size |
| `c10_noise.py` | Experiment C: noisy training, calibration and test records |
| `c11_analysis.py` | summary tables and quick-look figures |
| `c12_export.py` | results archive |

The settings of the released run are recorded in `configs/config.json`. The
fault definitions are summarised in `docs/fault_taxonomy.md` and the metrics in
`docs/metrics.md`.

## Trained weights

The notebook writes the weights to
`models/<dataset>/<scenario>/<architecture>_seed<seed>.pt`. They are not stored
in this repository. `analysis/recompute_predictions.py` uses the 25
clean-scenario LSTM weights to rebuild `results/derived/predictions_lstm.npz`.
