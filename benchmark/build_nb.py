import nbformat as nbf, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
md = lambda s: nbf.v4.new_markdown_cell(s.strip('\n'))
code = lambda name: nbf.v4.new_code_cell(open(os.path.join(HERE, 'cells', name)).read().rstrip('\n'))
cells = [
md('''
# DQ-Twin-Bench v3: sensor data quality and deep-learning prognostics

**Complete pipeline, from the raw data to the result tables.** Runtime on a Colab L4 GPU is about 2 to 3 hours.

### How to run
1. `Runtime > Change runtime type > L4 GPU`.
2. `Runtime > Run all`. Allow access to Google Drive when asked.
3. When the last cell finishes, the file `DQ_Twin_Bench_v3_results.zip` is downloaded. It is also kept on Drive.

### If Colab disconnects
Reconnect and choose `Runtime > Run all` again. Nothing is repeated: every trained model and every finished part of
an experiment is stored in `MyDrive/DQ_Twin_Bench_v3/` and is skipped on the next run. At most the model or the fault that
was in progress is redone (one to two minutes).

### What the notebook does
| Step | Content |
|---|---|
| 1 | Setup, Drive, configuration |
| 2 | C-MAPSS FD001 to FD004: download, SHA-256 check, preprocessing (the windows and the split are identical to the published study) |
| 3 | Second, independent dataset: lithium-ion cells cycled to end of life (real laboratory measurements) |
| 4, 5 | LSTM, 1D-CNN and Transformer, five seeds each; Monte Carlo dropout; split-conformal 95% intervals |
| 6, 7 | Twelve fault operators at five severities; accuracy, interval and decision metrics |
| 8 | **Experiment A**: main sweep on every dataset (12 faults x 5 severities x 10 realisations) |
| 9 | **Experiment B**: noise, bias and drift at equal disturbance size, on equal numbers of channels, in controlled directions |
| 10 | **Experiment C**: models trained and calibrated on noisy records, faults injected on top |
| 11, 12 | Summary tables, quick-look figures, results archive |

All models are trained again, so the numbers will be close to the published ones but not identical.

Do not change `CFG` after the first run. A run can only be resumed with the settings it was started with.
'''),
code('c01_setup.py'),
md('## Data'),
code('c02_cmapss.py'),
code('c03_battery.py'),
md('## Models, training and calibration'),
code('c04_models.py'),
code('c05_train.py'),
md('## Faults and metrics'),
code('c06_faults.py'),
code('c07_eval.py'),
md('## Experiments'),
code('c08_main.py'),
code('c09_matched.py'),
code('c10_noise.py'),
md('## Results'),
code('c11_analysis.py'),
code('c12_export.py'),
md('''
### After the run
Send back `DQ_Twin_Bench_v3_results.zip` (downloaded by the last cell, also in `MyDrive/DQ_Twin_Bench_v3/`). It holds every evaluation
as CSV, the summary tables, the training log and the configuration. The trained models stay on Drive in `models/`.
'''),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'L4'},
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}})
nbf.validate(nb)
nbf.write(nb, sys.argv[1]); print('written', sys.argv[1], len(cells), 'cells')
