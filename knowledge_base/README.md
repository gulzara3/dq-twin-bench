# Fault-to-decision knowledge base

`dq_twin_bench_knowledge_base.json` records, for each of the twelve faults, what
the benchmark measured and up to which severity a prognosis can still be used.
It is Supplementary Data S2 of the paper. The file is built from the released
results by `analysis/build_knowledge_base.py`.

## Schema

```
name, version, description
definitions
    severity_levels            [1, 2, 3, 4, 5]
    decision_safe              the three conditions, in words
    decision_safe_limit        how the limit is derived
    risk_class                 I: limit 0, II: limit 1 to 3, III: limit 4 or 5
    pooling, alarm, maintenance_cost
assets
    cmapss_turbofan            clean_reference: coverage, alarm rates, RMSE
    lithium_ion_cells          clean_reference, note
faults                         list of twelve entries
    id                         code used in the CSV files, e.g. "missing_mnar"
    name                       name used in the paper
    family                     Value, Completeness, Availability, Timing or Context
    data_quality_dimension
    observable_signature       what the fault looks like in the data stream
    severity_parameter         what the five levels vary
    severity_values            value of the parameter at levels 1 to 5
    consequences               one block per asset
        corruption_robustness_index     RMSE ratio to clean input, levels 1 to 5
        interval_coverage               coverage of nominal 95% intervals
        false_alarm_rate
        missed_alarm_rate
        maintenance_cost_ratio
        decision_safe_limit             at tolerance 0.05 and 0.10
        risk_class                      from the limit at tolerance 0.05
        conditions_violated_by_level_tolerance_0.05
        first_violation_tolerance_0.05  level and conditions, or null
    recommended_response
```

All per-level lists have five entries, for severity levels 1 to 5. Values are
means over architectures, five training seeds and ten injection seeds; the
C-MAPSS block is also pooled over the four subsets.

## Use

```bash
python analysis/query_knowledge_base.py                  # all faults with class and limit
python analysis/query_knowledge_base.py sensor_dropout 1
python analysis/query_knowledge_base.py drift 2 --asset lithium_ion_cells
```

A data-quality monitor that has detected a fault type and estimated its
severity can import `lookup` from `analysis/query_knowledge_base.py`. The entry
it returns holds the risk class, whether the level is decision-safe, the
expected coverage and alarm rates, and the recommended response.

## Adding an asset

Run the benchmark notebook on the new asset, append its rows to the result
files under a new `dataset` code, add the code to `build_knowledge_base.py` and
rebuild. The schema does not change: the new asset becomes one more block under
`assets` and under the `consequences` of every fault.

## Limits of the knowledge base

- The limits depend on the tolerance and on the five tested levels. A limit of
  0 means only that the mildest tested level already breaks a condition.
- Values are pooled means, so they describe a fleet average and may not hold for
  a single unit.
- The lithium-ion block rests on eleven test cells and is indicative.
- The recommended responses follow from the direction of the measured errors.
  They were not tested as interventions.
