# Fault taxonomy

Twelve faults act on the normalised sensor windows of shape (units, 30 cycles,
channels). Values are in normalised sensor units (z-scores). Severity runs from
1 (incipient) to 5 (gross failure). Each fault and severity is realised with ten
injection seeds. The reference implementation is cell 6 of the notebook
(`benchmark/cells/c06_faults.py`).

In Experiment A (main sweep) and Experiment B (matched size), the models are
trained and calibrated on clean records and the faults enter at test time only.
In Experiment C, Gaussian noise with a standard deviation of 0.10 or 0.25 is
added once to the training, calibration and test records, and the faults are
injected on top.

## The twelve faults (Experiments A and C)

| Code in the CSV files | Name in the paper | Family | Data-quality dimension | Severity parameters, levels 1 to 5 |
|---|---|---|---|---|
| `gaussian_noise` | Gaussian noise | Value | Accuracy | standard deviation 0.05, 0.1, 0.25, 0.5, 1.0 on all channels |
| `nongaussian_noise` | Heavy-tailed noise | Value | Accuracy | Student-t with 3 degrees of freedom, scale 0.05, 0.1, 0.2, 0.35, 0.6 on all channels |
| `bias_offset` | Calibration bias | Value | Accuracy | positive offset of 0.1, 0.25, 0.5, 1.0, 2.0 on 7, 14, 21, 36, 50% of the channels |
| `drift` | Calibration drift | Value | Accuracy, currency | positive linear ramp from zero to 0.1, 0.2, 0.5, 1.0, 2.0 at the window end, on all channels |
| `missing_mcar` | MCAR missingness | Completeness | Completeness | independent deletion of 5, 10, 20, 35, 50% of the readings |
| `missing_mar` | MAR missingness | Completeness | Completeness | deletion of all other channels at the cycles where a reference channel exceeds its upper 5, 10, 20, 35, 50% quantile |
| `missing_mnar` | MNAR missingness | Completeness | Completeness | deletion of the readings above the upper 5, 10, 20, 35, 50% quantile of their own channel |
| `sensor_dropout` | Sensor dropout | Availability | Completeness, accessibility | 7, 14, 21, 36, 50% of the channels set to zero |
| `timestamp_jitter` | Timestamp jitter | Timing | Timeliness, consistency | 1, 2, 4, 8, 12 swaps of adjacent samples |
| `channel_desync` | Channel desynchronisation | Timing | Timeliness, consistency | 7, 14, 21, 36, 50% of the channels delayed by 1, 2, 3, 4, 6 cycles, edge value held |
| `sampling_reduction` | Sampling reduction | Timing | Timeliness | decimate and hold by a factor of 2, 3, 4, 6, 10 |
| `concept_drift` | Regime shift | Context | Believability, currency | gain 1.05, 1.1, 1.25, 1.5, 2.0 with offset 0.05, 0.1, 0.25, 0.5, 1.0 on all channels |

A share of channels is rounded to a whole number with a minimum of one. On the
14 C-MAPSS channels, 7, 14, 21, 36 and 50% are 1, 2, 3, 5 and 7 channels.

## Notes

- **Missing values.** Deleted readings are replaced by the last observed value
  of the same channel (forward fill). If nothing was observed earlier in the
  window, zero is used, which is the channel mean in normalised units.
- **Missingness mechanisms.** MCAR deletes readings independently of any value.
  MAR deletes readings depending on the observed level of a reference channel.
  MNAR deletes the highest readings of each channel, so the loss depends on the
  missing values themselves. The three mechanisms share one rate grid.
- **Channel selection.** Calibration bias, sensor dropout, channel
  desynchronisation and the reference channel of MAR loss are drawn at random
  for each realisation. This is why these faults vary most across injection
  seeds.
- **Direction.** In Experiments A and C the offsets and ramps of bias, drift and
  regime shift are positive. Whether a positive shift looks like wear depends on
  the channel, which is what Experiment B controls.

## Matched-size design (Experiment B)

The four value faults (Gaussian noise, heavy-tailed noise, bias and drift) are
applied in matched form, so that they can be compared at equal size.

| Factor | Levels |
|---|---|
| Size | root mean square of the disturbance over the 30-cycle window: 0.05, 0.1, 0.25, 0.5, 1.0 |
| Channels | 1, 3 or 14 on C-MAPSS; 1 or 7 on the lithium-ion cells |
| Direction (bias and drift) | `toward_failure`, `away_from_failure`, `mixed` |

For drift, the end value of the ramp is about 1.72 times the RMS. For
heavy-tailed noise, the scale is the RMS divided by the square root of 3.

The direction is relative to the degradation trend of each channel. A channel
trends upward when its window-final reading correlates negatively with RUL in
the training data. The signs are stored in `results/channel_trend_signs.json`.
`toward_failure` moves every affected channel the way it moves as the unit
approaches failure, `away_from_failure` the opposite way, and `mixed` gives each
channel a random sign. The columns `rms`, `n_channels` and `direction` of
`results/sweep_matched.csv` record the design; noise rows have the direction
`none`.

## Ranking by damage

Pooled Corruption Robustness Index on C-MAPSS, averaged over subsets,
architectures, severities and seeds, with the decision-safe limit and risk class
of each fault (see `docs/metrics.md`).

| Rank | Fault | CRI | Decision-safe limit | Risk class |
|---|---|---|---|---|
| 1 | Calibration drift | 2.61 | 0 | I |
| 2 | MNAR missingness | 2.35 | 0 | I |
| 3 | Regime shift | 1.72 | 1 | II |
| 4 | Calibration bias | 1.55 | 3 | II |
| 5 | Sampling reduction | 1.47 | 1 | II |
| 6 | Sensor dropout | 1.46 | 0 | I |
| 7 | MAR missingness | 1.46 | 1 | II |
| 8 | Heavy-tailed noise | 1.30 | 3 | II |
| 9 | Gaussian noise | 1.25 | 3 | II |
| 10 | MCAR missingness | 1.10 | 4 | III |
| 11 | Channel desynchronisation | 1.04 | 4 | III |
| 12 | Timestamp jitter | 1.00 | 5 | III |
