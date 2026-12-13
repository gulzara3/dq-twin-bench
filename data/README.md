# Data

Two datasets are used. Neither is redistributed in raw form. The processed
windows that the models were trained and tested on are stored in
`data/processed/`, so the analysis and the notebook's evaluation stages can be
followed without the raw files.

## C-MAPSS turbofan engines

The NASA C-MAPSS turbofan engine degradation simulation dataset (subsets FD001
to FD004) is distributed by the NASA Prognostics Center of Excellence:

https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

Please cite the dataset authors: A. Saxena, K. Goebel, D. Simon and N. Eklund,
"Damage propagation modeling for aircraft engine run-to-failure simulation",
International Conference on Prognostics and Health Management, 2008,
https://doi.org/10.1109/PHM.2008.4711414.

The notebook downloads the twelve text files and accepts them only if their
SHA-256 digests match the values below. If the NASA server refuses the request,
it falls back to two public mirrors and applies the same check.

| File | SHA-256 |
|---|---|
| `train_FD001.txt` | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| `train_FD002.txt` | `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f` |
| `train_FD003.txt` | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| `train_FD004.txt` | `27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218` |
| `test_FD001.txt` | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| `test_FD002.txt` | `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02` |
| `test_FD003.txt` | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| `test_FD004.txt` | `1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5` |
| `RUL_FD001.txt` | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |
| `RUL_FD002.txt` | `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b` |
| `RUL_FD003.txt` | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |
| `RUL_FD004.txt` | `196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1` |

On Windows: `certutil -hashfile train_FD001.txt SHA256`. On macOS or Linux:
`shasum -a 256 train_FD001.txt`.

Preprocessing, as recorded in `configs/config.json`:

- 14 of the 21 sensor channels are kept: s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21
- window length 30 cycles, stride 1
- RUL labels are capped at 125 cycles, for training and for testing
- sensors are standardised with the statistics of all training engines; for
  FD002 and FD004 this is done within each of six operating regimes found by
  k-means
- 15% of the training engines are held out as validation engines (split seed 42)

## Lithium-ion cells

The second dataset contains commercial lithium iron phosphate cells that were
cycled to end of life under fast-charging protocols: K. A. Severson et al.,
"Data-driven prediction of battery cycle life before capacity degradation",
Nature Energy 4, 383-391, 2019, https://doi.org/10.1038/s41560-019-0356-8.
The files are available from https://data.matr.io/1/ .

Preprocessing:

- seven per-cycle channels: discharge capacity, charge capacity, internal
  resistance, mean, minimum and maximum temperature, and charge time
- end of life is the first cycle at which the smoothed discharge capacity falls
  below 0.88 Ah; RUL counts the cycles to that point and is capped at 125
- isolated spikes are replaced by a rolling median
- the last 250 cycles of each cell are used, with a window length of 30 cycles
- cells are split by cell into training, validation and test sets (split seed 42);
  eight windows are drawn at random from each test cell

A cell is kept only if its end of life is observed in the file. In the released
run this left 43 cells, all from the batch of 30 June 2017: 26 for training, 6
for validation and 11 for testing. The other two batches contributed no cells
under this rule. The set is therefore small, and the paper states this as a
limitation.

## Processed arrays

`data/processed/<dataset>_w30_cap125.npz`, with `<dataset>` one of FD001, FD002,
FD003, FD004 and BATT.

| Array | Shape | Content |
|---|---|---|
| `Xtr` | (windows, 30, channels) | training windows, float32 |
| `ytr` | (windows,) | RUL label at the last cycle of each training window |
| `Xva` | (windows, 30, channels) | validation windows from held-out units |
| `yva` | (windows,) | RUL labels of the validation windows |
| `Xte` | (test windows, 30, channels) | C-MAPSS: final window of each test engine; cells: eight windows per test cell |
| `yte` | (test windows,) | true RUL of each test window |
| `te_ids` | (engines,) | engine identifiers of the test set (C-MAPSS only) |

| Dataset | Channels | Training windows | Validation windows | Test windows | Test windows with RUL of 30 or less |
|---|---|---|---|---|---|
| FD001 | 14 | 15,332 | 2,399 | 100 | 25 |
| FD002 | 14 | 39,424 | 6,795 | 259 | 61 |
| FD003 | 14 | 18,749 | 3,071 | 100 | 20 |
| FD004 | 14 | 45,594 | 8,434 | 248 | 53 |
| BATT | 7 | 5,643 | 1,326 | 88 | 14 |

```python
import numpy as np

d = np.load("data/processed/FD001_w30_cap125.npz")
X_test, y_test = d["Xte"], d["yte"]      # (100, 30, 14), (100,)
```
