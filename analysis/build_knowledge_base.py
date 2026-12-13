"""Build the fault-to-decision knowledge base (Supplementary Data S2) from the released results.

For every fault and severity level the script pools interval coverage, false-alarm
rate and missed-alarm rate over architectures, training seeds and injection seeds
(for C-MAPSS also over the four subsets). A level is decision-safe when coverage
falls by no more than a tolerance and both alarm rates rise by no more than the
same tolerance, relative to clean input. The decision-safe limit of a fault is the
highest tested level that is decision-safe together with every lower level.

Usage:
    python analysis/build_knowledge_base.py            # writes knowledge_base/dq_twin_bench_knowledge_base.json
    python analysis/build_knowledge_base.py --check    # rebuilds in memory and compares with the stored file
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "knowledge_base" / "dq_twin_bench_knowledge_base.json"
CMAPSS = ["FD001", "FD002", "FD003", "FD004"]
LEVELS = [1, 2, 3, 4, 5]
TOLERANCES = (0.05, 0.10)

# Faults in the order of their pooled robustness index on C-MAPSS (Table 6 of the paper).
ORDER = [
    "drift",
    "missing_mnar",
    "concept_drift",
    "bias_offset",
    "sampling_reduction",
    "sensor_dropout",
    "missing_mar",
    "nongaussian_noise",
    "gaussian_noise",
    "missing_mcar",
    "channel_desync",
    "timestamp_jitter",
]
NAMES = {
    "drift": "Calibration drift",
    "missing_mnar": "MNAR missingness",
    "concept_drift": "Regime shift",
    "bias_offset": "Calibration bias",
    "sampling_reduction": "Sampling reduction",
    "sensor_dropout": "Sensor dropout",
    "missing_mar": "MAR missingness",
    "nongaussian_noise": "Heavy-tailed noise",
    "gaussian_noise": "Gaussian noise",
    "missing_mcar": "MCAR missingness",
    "channel_desync": "Channel desynchronisation",
    "timestamp_jitter": "Timestamp jitter",
}
# family, data-quality dimension, observable signature, severity parameter, values at levels 1 to 5
META = {
    "gaussian_noise": (
        "Value",
        "Accuracy",
        "Zero-mean scatter around the signal on all channels",
        "noise standard deviation",
        [0.05, 0.1, 0.25, 0.5, 1.0],
    ),
    "nongaussian_noise": (
        "Value",
        "Accuracy",
        "Scatter with occasional large spikes on all channels",
        "Student-t scale (3 degrees of freedom)",
        [0.05, 0.1, 0.2, 0.35, 0.6],
    ),
    "bias_offset": (
        "Value",
        "Accuracy",
        "Constant positive offset on a subset of channels",
        "offset; share of channels in %",
        [[0.1, 7], [0.25, 14], [0.5, 21], [1.0, 36], [2.0, 50]],
    ),
    "drift": (
        "Value",
        "Accuracy, currency",
        "Offset that grows within the window on all channels",
        "ramp value at the window end",
        [0.1, 0.2, 0.5, 1.0, 2.0],
    ),
    "missing_mcar": (
        "Completeness",
        "Completeness",
        "Gaps scattered independently of the signal",
        "share of deleted readings in %",
        [5, 10, 20, 35, 50],
    ),
    "missing_mar": (
        "Completeness",
        "Completeness",
        "Gaps at the cycles where a reference channel is high",
        "upper quantile of the reference channel in %",
        [5, 10, 20, 35, 50],
    ),
    "missing_mnar": (
        "Completeness",
        "Completeness",
        "Gaps at the highest readings of the affected channel",
        "upper quantile of the own channel in %",
        [5, 10, 20, 35, 50],
    ),
    "sensor_dropout": (
        "Availability",
        "Completeness, accessibility",
        "One or more channels flat at zero",
        "share of channels set to zero in %",
        [7, 14, 21, 36, 50],
    ),
    "timestamp_jitter": ("Timing", "Timeliness, consistency", "Adjacent samples exchanged", "number of swaps in the window", [1, 2, 4, 8, 12]),
    "channel_desync": ("Timing", "Timeliness, consistency", "A subset of channels lags the others", "lag in cycles", [1, 2, 3, 4, 6]),
    "sampling_reduction": ("Timing", "Timeliness", "Values held constant over several cycles", "decimation factor", [2, 3, 4, 6, 10]),
    "concept_drift": (
        "Context",
        "Believability, currency",
        "Gain and offset change on all channels",
        "gain; offset",
        [[1.05, 0.05], [1.1, 0.1], [1.25, 0.25], [1.5, 0.5], [2.0, 1.0]],
    ),
}
RESPONSE = {
    "drift": "Suspend interval-based decisions when a shared offset trend is detected and recalibrate the sensors.",
    "missing_mnar": "Treat the prognosis as unreliable at any gap rate and inspect the acquisition chain.",
    "sensor_dropout": "Flag the prognosis and restore the channel before the prognosis is used again.",
    "concept_drift": "Check the operating condition against the training range and widen the decision margin.",
    "sampling_reduction": "Verify the acquisition rate and widen the decision margin for reduced-rate windows.",
    "missing_mar": "Audit the dependence of the gaps on other channels and widen the decision margin.",
    "bias_offset": "Continue below the limit and schedule a zero and span check above it.",
    "nongaussian_noise": "Continue below the limit and re-check the signal chain above it.",
    "gaussian_noise": "Continue below the limit and re-check the signal chain above it.",
    "missing_mcar": "Log the event and continue.",
    "channel_desync": "Log the event and continue.",
    "timestamp_jitter": "Log the event and continue.",
}


def pooled(sweep, baseline, datasets):
    """Mean outcomes per fault and severity, and the clean-input reference, for a group of datasets."""
    x = sweep[sweep.dataset.isin(datasets)]
    b = baseline[baseline.dataset.isin(datasets)]
    g = x.groupby(["corruption", "severity"])[["PICP", "FalseAlarmRate", "MissRate", "MaintCost"]].mean()
    clean = b[["PICP", "FalseAlarmRate", "MissRate", "MaintCost", "RMSE"]].mean()
    # robustness index: corrupted RMSE over clean RMSE per dataset and architecture, then averaged
    cr = x.groupby(["dataset", "model", "corruption", "severity"]).RMSE.mean().reset_index()
    cr = cr.merge(b.groupby(["dataset", "model"]).RMSE.mean().rename("clean").reset_index())
    cr["ratio"] = cr.RMSE / cr.clean
    g["CRI"] = cr.groupby(["corruption", "severity"]).ratio.mean()
    g["cost_ratio"] = g.MaintCost / clean.MaintCost
    return g, clean


def violated(g, clean, fault, tol):
    """Conditions broken at each level: coverage loss, false-alarm rise, missed-alarm rise beyond the tolerance."""
    x = g.loc[fault]
    out = []
    for lev in LEVELS:
        v = []
        if clean.PICP - x.PICP.loc[lev] > tol:
            v.append("coverage")
        if x.FalseAlarmRate.loc[lev] - clean.FalseAlarmRate > tol:
            v.append("false_alarms")
        if x.MissRate.loc[lev] - clean.MissRate > tol:
            v.append("missed_alarms")
        out.append(v)
    return out


def safe_limit(conditions):
    limit = 0
    for lev, v in zip(LEVELS, conditions):
        if v:
            break
        limit = lev
    return limit


def risk_class(limit):
    return "I" if limit == 0 else ("II" if limit <= 3 else "III")


def consequences(g, clean, fault):
    x = g.loc[fault]
    by_tol = {tol: violated(g, clean, fault, tol) for tol in TOLERANCES}
    limits = {tol: safe_limit(v) for tol, v in by_tol.items()}
    first = next(((lev, v) for lev, v in zip(LEVELS, by_tol[0.05]) if v), None)
    return {
        "corruption_robustness_index": [round(float(v), 2) for v in x.CRI],
        "interval_coverage": [round(float(v), 3) for v in x.PICP],
        "false_alarm_rate": [round(float(v), 3) for v in x.FalseAlarmRate],
        "missed_alarm_rate": [round(float(v), 3) for v in x.MissRate],
        "maintenance_cost_ratio": [round(float(v), 2) for v in x.cost_ratio],
        "decision_safe_limit": {"tolerance_0.05": limits[0.05], "tolerance_0.10": limits[0.10]},
        "risk_class": risk_class(limits[0.05]),
        "conditions_violated_by_level_tolerance_0.05": by_tol[0.05],
        "first_violation_tolerance_0.05": None if first is None else {"level": first[0], "conditions": first[1]},
    }


def reference(clean):
    return {
        "interval_coverage": round(float(clean.PICP), 3),
        "false_alarm_rate": round(float(clean.FalseAlarmRate), 3),
        "missed_alarm_rate": round(float(clean.MissRate), 3),
        "rmse": round(float(clean.RMSE), 2),
    }


def build():
    sweep = pd.read_csv(ROOT / "results" / "sweep_main.csv")
    baseline = pd.read_csv(ROOT / "results" / "baseline.csv")
    sweep = sweep[sweep.scenario == "clean"]
    baseline = baseline[baseline.scenario == "clean"]
    g_c, clean_c = pooled(sweep, baseline, CMAPSS)
    g_b, clean_b = pooled(sweep, baseline, ["BATT"])
    kb = {
        "name": "DQ-Twin-Bench fault-to-decision knowledge base",
        "version": "1.0",
        "description": "Measured consequences of twelve sensor data-quality faults for deep-learning remaining useful life models, with decision-safe severity limits.",
        "definitions": {
            "severity_levels": LEVELS,
            "decision_safe": "A level is decision-safe when interval coverage falls by no more than the tolerance and the false-alarm and missed-alarm rates each rise by no more than the tolerance, relative to clean input.",
            "decision_safe_limit": "Highest tested level that is decision-safe together with every lower level; 0 means that level 1 already violates a condition.",
            "risk_class": {"I": "limit 0", "II": "limit 1 to 3", "III": "limit 4 or 5"},
            "pooling": "Means over architectures (LSTM, CNN, Transformer), five training seeds and ten injection seeds; C-MAPSS values are also pooled over FD001 to FD004.",
            "alarm": "An alarm is raised when the predicted remaining useful life is 30 cycles or less.",
            "maintenance_cost": "10 per false alarm and 50 per missed alarm, given as a ratio to the clean-input cost.",
        },
        "assets": {
            "cmapss_turbofan": {"clean_reference": reference(clean_c)},
            "lithium_ion_cells": {"clean_reference": reference(clean_b), "note": "43 cells from one batch, 11 test cells; limits are indicative."},
        },
        "faults": [],
    }
    for fault in ORDER:
        family, dimension, signature, parameter, values = META[fault]
        kb["faults"].append(
            {
                "id": fault,
                "name": NAMES[fault],
                "family": family,
                "data_quality_dimension": dimension,
                "observable_signature": signature,
                "severity_parameter": parameter,
                "severity_values": values,
                "consequences": {"cmapss_turbofan": consequences(g_c, clean_c, fault), "lithium_ion_cells": consequences(g_b, clean_b, fault)},
                "recommended_response": RESPONSE[fault],
            }
        )
    return kb


if __name__ == "__main__":
    kb = build()
    if "--check" in sys.argv:
        stored = json.loads(TARGET.read_text(encoding="utf-8"))
        if stored != kb:
            sys.exit("knowledge base on disk differs from the one rebuilt from the results")
        print("knowledge base on disk equals the one rebuilt from the results")
    else:
        TARGET.parent.mkdir(exist_ok=True)
        TARGET.write_text(json.dumps(kb, indent=2) + "\n", encoding="utf-8")
        classes = [f["consequences"]["cmapss_turbofan"]["risk_class"] for f in kb["faults"]]
        print(
            f"written {TARGET.relative_to(ROOT)}: {len(kb['faults'])} faults, classes on C-MAPSS I/II/III = "
            f"{classes.count('I')}/{classes.count('II')}/{classes.count('III')}"
        )
