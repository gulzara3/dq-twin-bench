# DQ-Twin-Bench

**A severity-graded benchmark of sensor data-quality faults for deep-learning prognostics, with a fault-to-decision knowledge base.**

[![checks](https://github.com/gulzara3/dq-twin-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/gulzara3/dq-twin-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

This repository accompanies the paper

> G. Alam, "Sensor data quality and maintenance decision reliability in deep-learning prognostics: a severity-graded benchmark and fault-to-decision knowledge base", manuscript under review, 2026.

Deep-learning models for remaining useful life (RUL) are trained on clean sensor records but run on streams whose quality degrades. DQ-Twin-Bench measures what that degradation does to prediction error, to the coverage of conformal prediction intervals and to alarm-based maintenance decisions. The measurements are then condensed into a machine-readable knowledge base that gives, for each fault, the severity up to which a prognosis can still be used.

![Structure of DQ-Twin-Bench](figures/fig01.png)

## What is in the benchmark

| Element | Setting |
|---|---|
| Data | NASA C-MAPSS turbofan subsets FD001 to FD004, and 43 lithium-ion cells cycled to end of life |
| Models | LSTM, 1D-CNN and Transformer; 165 trained models (75 on clean records, 90 on noisy records) |
| Uncertainty | Monte Carlo dropout (30 passes) with split-conformal calibration at 95% |
| Faults | 12 faults: Gaussian and heavy-tailed noise, calibration bias and drift, MCAR, MAR and MNAR missingness, sensor dropout, timestamp jitter, channel desynchronisation, sampling reduction, regime shift |
| Severities | 5 levels per fault, 10 injection seeds per level |
| Experiment A, main sweep | every fault and severity on every model trained on clean records: 45,000 evaluations |
| Experiment B, matched size | noise, bias and drift at equal RMS, on equal numbers of channels, in three directions: 84,000 evaluations |
| Experiment C, noisy records | the main sweep with Gaussian noise in the training, calibration and test records: 54,000 evaluations |
| Metrics | RMSE, MAE, R2, PHM08 score, interval coverage and width, false-alarm rate, missed-alarm rate, maintenance cost |

In total the release holds 183,000 corrupted evaluations and 165 clean references.

## Main results

Values are for C-MAPSS, pooled over subsets, architectures and seeds, unless stated.

| Finding | Evidence |
|---|---|
| Calibration drift and MNAR missingness are the two most damaging faults | They are the top two in all 12 subset and architecture combinations. Drift multiplies RMSE by 2.4 to 2.8 on average. |
| Gaussian noise is comparatively mild | It ranks ninth of twelve, with RMSE up by 16% to 40%. |
| Drift stays worse than noise at equal size | With all 14 channels affected at an RMS of 1.0, drift toward failure multiplies RMSE by 5.0 and noise by 1.9. |
| The direction of a drift decides the decision error | Drift toward the degradation trend gives a false-alarm rate of 0.95. Drift away from it gives a missed-alarm rate of 0.98. |
| The missingness mechanism matters more than the rate | MNAR loss raises the missed-alarm rate from 0.10 to 0.98 at a 20% rate. Random loss of half the readings leaves it at 0.12. |
| Conformal intervals fail without warning | Under severe drift, nominal 95% intervals cover 23% of engines and become narrower. |
| The ranking survives noisy training data | With noise in training and calibration, the rank correlation with the clean-training ranking is 0.98 to 0.99. |
| The ranking largely carries over to battery cells | The rank correlation between the cells and C-MAPSS is 0.78. |

![Decision-level outcomes](figures/fig08.png)

*False-alarm rate against missed-alarm rate as severity grows, and the maintenance cost ratio at severity 5.*

## Decision-safe limits and the knowledge base

A fault level is called decision-safe when interval coverage falls by no more than 0.05 and the false-alarm and missed-alarm rates each rise by no more than 0.05, relative to clean input. The decision-safe limit of a fault is the highest tested level that meets these conditions together with every lower level.

| Risk class | Faults (C-MAPSS) | Meaning |
|---|---|---|
| I | calibration drift, MNAR missingness, sensor dropout | no tolerable level among those tested |
| II | regime shift, sampling reduction, MAR missingness (level 1); calibration bias, heavy-tailed noise, Gaussian noise (level 3) | tolerable up to a bounded level |
| III | MCAR missingness, channel desynchronisation (level 4); timestamp jitter (level 5) | tolerable over almost the whole tested range |

![Decision-safe severity map](figures/fig13.png)

The limits, the full severity curves, the first condition that fails and a recommended response are stored in [`knowledge_base/dq_twin_bench_knowledge_base.json`](knowledge_base/dq_twin_bench_knowledge_base.json). This file is Supplementary Data S2 of the paper. A monitoring system can query it by fault type and severity:

```bash
python analysis/query_knowledge_base.py                 # list the faults with class and limit
python analysis/query_knowledge_base.py missing_mnar 1  # one fault at one severity level
```

```python
import sys
sys.path.insert(0, "analysis")
from query_knowledge_base import lookup

entry = lookup("drift", 2)             # C-MAPSS; add asset="lithium_ion_cells" for the cells
print(entry["decision_safe"], entry["interval_coverage"], entry["recommended_response"])
```

The schema is described in [knowledge_base/README.md](knowledge_base/README.md). The recommended responses follow from the direction of the measured errors. They were not tested as interventions.

## Repository layout

```
dq-twin-bench/
├── analysis/                 scripts that rebuild the quoted numbers, the knowledge base and the figures
│   ├── paper_numbers.py          every number and table of the paper and the supplement
│   ├── build_knowledge_base.py   decision-safe limits and the knowledge base
│   ├── query_knowledge_base.py   look-up by fault and severity
│   ├── verify_claims.py          60 checks of the numbers quoted in the paper
│   ├── make_figures.py           Figs. 3 to 12 and S1 to S45
│   ├── make_fig01_framework.py   Fig. 1
│   ├── make_fig13_decision_map.py  Fig. 13
│   ├── recompute_predictions.py  LSTM predictions for the reliability diagrams (needs PyTorch and the weights)
│   └── figstyle.py               shared matplotlib settings
├── benchmark/                the complete pipeline as a Colab notebook, and the source of each cell
├── configs/                  configuration written by the benchmark run
├── data/                     processed windows of both datasets and notes on the raw data
├── docs/                     fault taxonomy and metric definitions
├── figures/                  figures of the paper and of the supplement
├── knowledge_base/           the fault-to-decision knowledge base (Supplementary Data S2)
├── results/                  raw results of all 183,000 evaluations, tables written by the run, derived files
├── tests/                    integrity tests for the released results
└── reproduce.py              runs the analysis and the checks in one step
```

## Quick start

```bash
git clone https://github.com/gulzara3/dq-twin-bench.git
cd dq-twin-bench
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` recomputes the numbers of the paper from the raw results, rebuilds the knowledge base and compares it with the stored file, and checks the quoted numbers. It needs no GPU and finishes in under a minute. Add `--figures` to redraw the figures as well.

The steps can also be run one at a time:

```bash
python analysis/paper_numbers.py
python analysis/build_knowledge_base.py --check
python analysis/verify_claims.py
python analysis/make_figures.py
python analysis/make_fig01_framework.py
python analysis/make_fig13_decision_map.py
pytest -q                                   # needs: pip install pytest
```

Redrawn figures can differ from the stored ones by a few pixels, because text layout depends on the matplotlib version.

## Running the benchmark from the raw data

[`benchmark/DQ_Twin_Bench_v3.ipynb`](benchmark/DQ_Twin_Bench_v3.ipynb) is the complete pipeline: data download with checksum verification, preprocessing, training, conformal calibration, fault injection, the three experiments and the result tables. It is written for Google Colab with a GPU and resumes after a disconnect. All models are trained again, so the numbers will be close to the released ones but not identical. See [benchmark/README.md](benchmark/README.md).

## Working with the results

Each row of `results/sweep_main.csv` and `results/sweep_matched.csv` is one evaluation of one trained model under one fault, severity and injection seed. `results/baseline.csv` holds the clean-input reference of each model. The column dictionary is in [results/README.md](results/README.md).

```python
import pandas as pd

sweep = pd.read_csv("results/sweep_main.csv")
base = pd.read_csv("results/baseline.csv")
keys = ["dataset", "scenario", "model"]

# Corruption Robustness Index: RMSE under a fault divided by clean RMSE
clean = base.groupby(keys).RMSE.mean().rename("clean").reset_index()
cri = sweep.groupby(keys + ["corruption"]).RMSE.mean().reset_index().merge(clean, on=keys)
cri["CRI"] = cri.RMSE / cri.clean
print(cri[cri.scenario == "clean"].groupby("corruption").CRI.mean().sort_values(ascending=False).round(2))
```

To compare your own model with the released ones, evaluate it under the same faults with the notebook, write its results in the same column layout and append them to the sweep.

## Documentation

- [Fault taxonomy](docs/fault_taxonomy.md): the twelve faults, their codes in the CSV files, their severity parameters and the matched-size design
- [Metrics](docs/metrics.md): definitions of every reported quantity, including the decision-safe limit
- [Knowledge base](knowledge_base/README.md): schema and use
- [Data](data/README.md): sources, checksums and the processed arrays
- [Results](results/README.md): files and column dictionary
- [Changelog](CHANGELOG.md): what changed between releases

## Limitations

- The injected faults are synthetic and parameterised. Their sizes are stated in normalised units and were not derived from sensor specifications.
- The lithium-ion set is small: 43 cells from one batch, eleven of them for testing. Its clean coverage (0.845) is below the nominal level, so its interval results carry less weight.
- The decision-safe limits depend on the tolerance, on the five tested levels and on pooled means. They describe a fleet average and may not hold for a single unit.
- The trained weights are not stored here. The notebook trains all models again; in the released run this took 0.62 hours on an NVIDIA A100.

## Citation

If you use the benchmark, its results, the knowledge base or the code, please cite the paper. GitHub shows a "Cite this repository" button generated from [CITATION.cff](CITATION.cff).

```bibtex
@unpublished{alam2026dqtwinbench,
  author = {Alam, Gulzar},
  title  = {Sensor data quality and maintenance decision reliability in deep-learning prognostics: a severity-graded benchmark and fault-to-decision knowledge base},
  note   = {Manuscript under review},
  year   = {2026}
}
```

Please also credit the data sets:

- C-MAPSS: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", International Conference on Prognostics and Health Management, 2008, https://doi.org/10.1109/PHM.2008.4711414.
- Lithium-ion cells: K. A. Severson et al., "Data-driven prediction of battery cycle life before capacity degradation", Nature Energy 4, 383-391, 2019, https://doi.org/10.1038/s41560-019-0356-8.

## License

Code is released under the [MIT License](LICENSE). Results, tables, figures and the knowledge base are released under [CC BY 4.0](LICENSE-DATA.md). The C-MAPSS data and the battery data belong to their owners and are not covered by these licenses.

## Contact

Dr. Gulzar Alam, Artificial Intelligence Collaboration Centre (AICC), School of Computing, Engineering and Intelligent Systems, Ulster University, g.alam@ulster.ac.uk. Questions and bug reports are welcome through GitHub issues.
