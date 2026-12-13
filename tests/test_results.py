"""Integrity tests for the released results and the knowledge base.

Run with:  pytest -q
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import build_knowledge_base  # noqa: E402
from query_knowledge_base import lookup  # noqa: E402

DATASETS = ["FD001", "FD002", "FD003", "FD004", "BATT"]
MODELS = ["LSTM", "CNN", "Transformer"]
FAULTS = set(build_knowledge_base.ORDER)
METRICS = ["RMSE", "MAE", "R2", "Score", "PICP", "MPIW", "FalseAlarmRate", "MissRate", "MaintCost"]


@pytest.fixture(scope="module")
def base():
    return pd.read_csv(ROOT / "results" / "baseline.csv")


@pytest.fixture(scope="module")
def main():
    return pd.read_csv(ROOT / "results" / "sweep_main.csv")


@pytest.fixture(scope="module")
def matched():
    return pd.read_csv(ROOT / "results" / "sweep_matched.csv")


@pytest.fixture(scope="module")
def kb():
    return json.loads((ROOT / "knowledge_base" / "dq_twin_bench_knowledge_base.json").read_text(encoding="utf-8"))


def test_baseline_has_one_row_per_model(base):
    assert len(base) == 165
    assert not base.duplicated(["dataset", "scenario", "model", "train_seed"]).any()
    assert set(base.dataset) == set(DATASETS) and set(base.model) == set(MODELS)
    assert base.groupby("scenario").size().to_dict() == {"clean": 75, "noise0.10": 45, "noise0.25": 45}


def test_main_sweep_is_complete(main):
    assert len(main) == 99000
    keys = ["dataset", "scenario", "model", "train_seed", "corruption", "severity", "inj_seed"]
    assert not main.duplicated(keys).any()
    assert set(main.corruption) == FAULTS
    assert sorted(main.severity.unique()) == [1, 2, 3, 4, 5]
    assert sorted(main.inj_seed.unique()) == list(range(10))
    clean = main[main.scenario == "clean"]
    assert len(clean) == 45000
    assert (clean.groupby(["dataset", "model", "train_seed"]).size() == 600).all()
    noisy = main[main.scenario != "clean"]
    assert len(noisy) == 54000 and sorted(noisy.train_seed.unique()) == [42, 43, 44]


def test_matched_sweep_is_complete(matched):
    assert len(matched) == 84000
    keys = ["dataset", "model", "train_seed", "corruption", "direction", "rms", "n_channels", "inj_seed"]
    assert not matched.duplicated(keys).any()
    assert sorted(matched.rms.unique()) == [0.05, 0.1, 0.25, 0.5, 1.0]
    assert set(matched.direction) == {"none", "toward_failure", "away_from_failure", "mixed"}
    assert set(matched[matched.dataset == "BATT"].n_channels) == {1, 7}
    assert set(matched[matched.dataset != "BATT"].n_channels) == {1, 3, 14}


@pytest.mark.parametrize("name", ["baseline.csv", "sweep_main.csv", "sweep_matched.csv"])
def test_metrics_are_finite_and_in_range(name):
    d = pd.read_csv(ROOT / "results" / name)
    assert np.isfinite(d[METRICS].values).all()
    for col in ["PICP", "FalseAlarmRate", "MissRate"]:
        assert d[col].between(0, 1).all()
    assert (d.RMSE > 0).all() and (d.MPIW > 0).all() and (d.MaintCost >= 0).all()


def test_every_sweep_row_has_a_clean_reference(base, main, matched):
    ref = set(map(tuple, base[["dataset", "scenario", "model", "train_seed"]].values))
    for d in (main, matched):
        used = set(map(tuple, d[["dataset", "scenario", "model", "train_seed"]].drop_duplicates().values))
        assert used <= ref


@pytest.mark.parametrize("dataset,channels,n_test", [("FD001", 14, 100), ("FD002", 14, 259), ("FD003", 14, 100), ("FD004", 14, 248), ("BATT", 7, 88)])
def test_processed_windows(dataset, channels, n_test):
    d = np.load(ROOT / "data" / "processed" / f"{dataset}_w30_cap125.npz")
    assert d["Xte"].shape == (n_test, 30, channels)
    for part in ("tr", "va", "te"):
        assert d["X" + part].shape[0] == d["y" + part].shape[0]
        assert d["X" + part].shape[1:] == (30, channels)
        assert d["y" + part].min() >= 0 and d["y" + part].max() <= 125
        assert np.isfinite(d["X" + part]).all()


def test_knowledge_base_matches_the_results(kb):
    assert build_knowledge_base.build() == kb


def test_knowledge_base_schema(kb):
    assert [f["id"] for f in kb["faults"]] == build_knowledge_base.ORDER
    for fault in kb["faults"]:
        assert len(fault["severity_values"]) == 5 and fault["recommended_response"]
        for asset in kb["assets"]:
            c = fault["consequences"][asset]
            for key in ["corruption_robustness_index", "interval_coverage", "false_alarm_rate", "missed_alarm_rate", "maintenance_cost_ratio"]:
                assert len(c[key]) == 5
            lim = c["decision_safe_limit"]
            assert 0 <= lim["tolerance_0.05"] <= lim["tolerance_0.10"] <= 5
            assert c["risk_class"] == build_knowledge_base.risk_class(lim["tolerance_0.05"])
            violated = c["conditions_violated_by_level_tolerance_0.05"]
            assert all(not v for v in violated[: lim["tolerance_0.05"]])
            if lim["tolerance_0.05"] < 5:
                assert violated[lim["tolerance_0.05"]]


def test_lookup(kb):
    entry = lookup("missing_mnar", 1, kb=kb)
    assert entry["risk_class"] == "I" and entry["decision_safe"] is False
    assert lookup("timestamp_jitter", 5, kb=kb)["decision_safe"] is True
    assert lookup("drift", 2, asset="lithium_ion_cells", kb=kb)["decision_safe"] is True
    with pytest.raises(KeyError):
        lookup("no_such_fault", 1, kb=kb)
    with pytest.raises(ValueError):
        lookup("drift", 6, kb=kb)


def test_numbers_quoted_in_the_paper():
    run = subprocess.run([sys.executable, str(ROOT / "analysis" / "verify_claims.py"), "--quiet"], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-2000:]
