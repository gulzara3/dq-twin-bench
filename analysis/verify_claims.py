"""Check the numbers quoted in the paper against the released results.

Every check recomputes one quoted value from the CSV files in results/ (or from
the knowledge base) and compares it with the value printed in the paper, to the
precision at which the paper states it.

Usage:
    python analysis/verify_claims.py            # prints every check
    python analysis/verify_claims.py --quiet    # prints failures and the summary only
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
QUIET = "--quiet" in sys.argv
FD = ["FD001", "FD002", "FD003", "FD004"]
ARCH = ["LSTM", "CNN", "Transformer"]
KEYS = ["dataset", "scenario", "model"]

base = pd.read_csv(ROOT / "results" / "baseline.csv")
main = pd.read_csv(ROOT / "results" / "sweep_main.csv")
matched = pd.read_csv(ROOT / "results" / "sweep_matched.csv")
kb = json.loads((ROOT / "knowledge_base" / "dq_twin_bench_knowledge_base.json").read_text(encoding="utf-8"))

clean_main = main[main.scenario == "clean"]
cm, bt = clean_main[clean_main.dataset.isin(FD)], clean_main[clean_main.dataset == "BATT"]
base_clean = base[base.scenario == "clean"]
bc, bb = base_clean[base_clean.dataset.isin(FD)], base_clean[base_clean.dataset == "BATT"]

results = []


def check(claim, got, expected, tol=None):
    """Numbers are compared within half a unit of the last quoted digit unless a tolerance is given."""
    if isinstance(expected, (list, tuple)):
        got = list(got)
        ok = len(got) == len(expected) and all(_close(g, e, tol) for g, e in zip(got, expected))
    else:
        ok = _close(got, expected, tol)
    results.append((ok, claim, got, expected))
    if not ok or not QUIET:
        shown = (
            [round(float(g), 4) for g in got] if isinstance(got, list) else (round(float(got), 4) if isinstance(got, (float, np.floating)) else got)
        )
        print(("ok    " if ok else "FAIL  ") + f"{claim}: {shown} (paper: {expected})")


def _close(got, expected, tol):
    if isinstance(expected, (int, np.integer)) and tol is None:
        return int(got) == int(expected)
    if tol is None:
        digits = len(str(expected).split(".")[1]) if "." in str(expected) else 0
        tol = 0.5 * 10 ** (-digits) + 1e-9
    return abs(float(got) - float(expected)) <= tol


def cri(sweep, by, reference=base):
    """RMSE under a fault divided by clean RMSE, per dataset, training scenario and architecture."""
    clean = reference.groupby(KEYS).RMSE.mean().rename("clean").reset_index()
    g = sweep.groupby(KEYS + by).RMSE.mean().reset_index().merge(clean, on=KEYS)
    g["CRI"] = g.RMSE / g.clean
    return g


def kendall_w(m):
    r = stats.rankdata(m, axis=1)
    k, n = r.shape
    return float(12 * ((r.sum(0) - k * (n + 1) / 2) ** 2).sum() / (k**2 * (n**3 - n)))


# ---------------------------------------------------------------- study size
check("trained models", len(base), 165)
check("models trained on clean records", len(base_clean), 75)
check("main sweep evaluations", len(clean_main), 45000)
check("main sweep evaluations on C-MAPSS", len(cm), 36000)
check("matched-size evaluations", len(matched), 84000)
check("noisy-record evaluations", int((main.scenario != "clean").sum()), 54000)
check("corrupted evaluations in total", len(main) + len(matched), 183000)

# ---------------------------------------------------------------- clean-input baselines
per = bc.groupby(["dataset", "model"]).RMSE.mean()
check("C-MAPSS clean RMSE, lowest subset and architecture mean", per.min(), 14.10)
check("C-MAPSS clean RMSE, highest subset and architecture mean", per.max(), 16.46)
check("C-MAPSS clean coverage of 95% intervals", bc.PICP.mean(), 0.935)
check("C-MAPSS clean false-alarm rate", bc.FalseAlarmRate.mean(), 0.019)
check("C-MAPSS clean missed-alarm rate", bc.MissRate.mean(), 0.100)
check("C-MAPSS clean maintenance cost", bc.MaintCost.mean(), 214.0)
perb = bb.groupby("model").RMSE.mean()
check("battery clean RMSE, lowest architecture mean", perb.min(), 17.5)
check("battery clean RMSE, highest architecture mean", perb.max(), 21.4)
check("battery clean coverage", bb.PICP.mean(), 0.845)
check("battery clean false-alarm rate", bb.FalseAlarmRate.mean(), 0.005)
check("battery clean missed-alarm rate", bb.MissRate.mean(), 0.152)

# ---------------------------------------------------------------- robustness index and ranking (Section 4.2)
g = cri(cm, ["corruption"])
by_arch = g.groupby(["corruption", "model"]).CRI.mean().unstack()[ARCH]
check("drift CRI for LSTM, CNN, Transformer", by_arch.loc["drift"], [2.65, 2.76, 2.41])
check("MNAR CRI for LSTM, CNN, Transformer", by_arch.loc["missing_mnar"], [2.45, 2.19, 2.41])
check("Gaussian noise CRI for LSTM, CNN, Transformer", by_arch.loc["gaussian_noise"], [1.16, 1.18, 1.40])
check("timestamp jitter CRI for LSTM, CNN, Transformer", by_arch.loc["timestamp_jitter"], [1.00, 1.00, 1.00])
g5 = cri(cm[cm.severity == 5], ["corruption"]).groupby(["corruption", "model"]).CRI.mean().unstack()[ARCH]
check("drift CRI at severity 5 for LSTM, CNN, Transformer", g5.loc["drift"], [4.70, 4.55, 4.04])
blocks = g.pivot_table(index=["dataset", "model"], columns="corruption", values="CRI")
ranks = blocks.rank(axis=1, ascending=False)
check("combinations (of 12) in which drift ranks first", int((ranks["drift"] == 1).sum()), 9)
check("combinations (of 12) in which MNAR loss ranks first", int((ranks["missing_mnar"] == 1).sum()), 3)
check("combinations (of 12) with drift and MNAR loss as the top two", int(((ranks["drift"] <= 2) & (ranks["missing_mnar"] <= 2)).sum()), 12)
pooled = blocks.mean()
check("rank of Gaussian noise among the twelve faults", int(pooled.rank(ascending=False)["gaussian_noise"]), 9)
check("Kendall W of the ranking over the 12 C-MAPSS combinations", kendall_w(blocks.values), 0.916)
g_all = cri(clean_main, ["corruption"]).pivot_table(index=["dataset", "model"], columns="corruption", values="CRI")
check("Kendall W over all 15 combinations", kendall_w(g_all.values), 0.855)
check("drift CRI on FD003", blocks.loc["FD003", "drift"].mean(), 3.23)

# ---------------------------------------------------------------- coverage, missingness, decisions (Sections 4.3 to 4.5)
picp = cm.groupby(["corruption", "severity"]).PICP.mean()
miss = cm.groupby(["corruption", "severity"]).MissRate.mean()
far = cm.groupby(["corruption", "severity"]).FalseAlarmRate.mean()
cost = cm.groupby(["corruption", "severity"]).MaintCost.mean() / bc.MaintCost.mean()
check("coverage under drift, severities 1 to 5", picp.loc["drift"], [0.875, 0.773, 0.443, 0.273, 0.230])
check("missed-alarm rate under MNAR loss, 5% to 50%", miss.loc["missing_mnar"], [0.409, 0.793, 0.976, 1.000, 1.000])
check("missed-alarm rate under MCAR loss of 50%", miss.loc[("missing_mcar", 5)], 0.118)
check("missed-alarm rate under MAR loss at severity 5", miss.loc[("missing_mar", 5)], 0.499)
check("missed-alarm rate under sensor dropout at severity 5", miss.loc[("sensor_dropout", 5)], 0.831)
check("false-alarm rate under drift at severity 5", far.loc[("drift", 5)], 0.712)
check(
    "cost ratio at severity 5: MNAR, dropout, MAR, drift",
    [cost.loc[(f, 5)] for f in ["missing_mnar", "sensor_dropout", "missing_mar", "drift"]],
    [9.29, 7.78, 4.56, 4.39],
)
check("cost ratio under drift at severities 1 and 2", [cost.loc[("drift", 1)], cost.loc[("drift", 2)]], [0.71, 0.60])

# ---------------------------------------------------------------- matched-size experiment (Section 4.8)
mc = matched[(matched.scenario == "clean") & matched.dataset.isin(FD)]
gm = cri(mc, ["corruption", "direction", "rms", "n_channels"]).groupby(["corruption", "direction", "n_channels", "rms"]).CRI.mean()
check("all channels, RMS 1.0: Gaussian noise CRI", gm[("gaussian_noise", "none", 14, 1.0)], 1.85)
check("all channels, RMS 1.0: heavy-tailed noise CRI", gm[("nongaussian_noise", "none", 14, 1.0)], 1.83)
check("all channels, RMS 1.0: bias toward failure CRI", gm[("bias_offset", "toward_failure", 14, 1.0)], 3.37)
check(
    "all channels, RMS 1.0: drift toward, away, mixed CRI",
    [gm[("drift", d, 14, 1.0)] for d in ["toward_failure", "away_from_failure", "mixed"]],
    [5.01, 3.61, 2.48],
)
check("drift toward failure at RMS 1.0 on 1 and 3 channels", [gm[("drift", "toward_failure", k, 1.0)] for k in (1, 3)], [1.47, 2.48])
check("Gaussian noise at RMS 1.0 on 1 channel", gm[("gaussian_noise", "none", 1, 1.0)], 1.09)
om = mc.groupby(["corruption", "direction", "n_channels", "rms"])[["FalseAlarmRate", "MissRate", "PICP"]].mean()
check("drift toward failure: false alarms, missed alarms, coverage", om.loc[("drift", "toward_failure", 14, 1.0)], [0.952, 0.006, 0.208])
check("drift away from failure: false alarms, missed alarms, coverage", om.loc[("drift", "away_from_failure", 14, 1.0)], [0.001, 0.982, 0.483])

# ---------------------------------------------------------------- noisy records (Section 4.9), training seeds 42 to 44
m3, b3 = main[main.train_seed.isin([42, 43, 44])], base[base.train_seed.isin([42, 43, 44])]
s3 = cri(m3[m3.dataset.isin(FD)], ["corruption"], reference=b3).groupby(["scenario", "corruption"]).CRI.mean().unstack("scenario")
check("rank correlation with clean training, noise 0.10", stats.spearmanr(s3["clean"], s3["noise0.10"])[0], 0.993)
check("rank correlation with clean training, noise 0.25", stats.spearmanr(s3["clean"], s3["noise0.25"])[0], 0.979)

# ---------------------------------------------------------------- lithium-ion cells (Section 4.10)
gb = cri(bt, ["corruption"]).groupby("corruption").CRI.mean()
check(
    "battery CRI: MNAR, drift, dropout, bias", [gb[f] for f in ["missing_mnar", "drift", "sensor_dropout", "bias_offset"]], [1.48, 1.37, 1.37, 1.31]
)
check("rank correlation of the fault ranking, cells against C-MAPSS", stats.spearmanr(pooled.sort_index(), gb.sort_index())[0], 0.783)
check("battery missed-alarm rate under positive drift at severity 5", bt[(bt.corruption == "drift") & (bt.severity == 5)].MissRate.mean(), 0.888)

# ---------------------------------------------------------------- paired tests (Section 4.6), from results/derived
wil = ROOT / "results" / "derived" / "wilcoxon_cmapss.csv"
if wil.exists():
    w = pd.read_csv(wil)
    check("paired Wilcoxon tests", len(w), 144)
    check("tests significant before correction", int((w.p < 0.05).sum()), 111)
    check("tests significant after Holm correction", int(w.sig.sum()), 91)

# ---------------------------------------------------------------- decision-safe limits (Section 4.11)
limits = {f["id"]: f["consequences"]["cmapss_turbofan"]["decision_safe_limit"] for f in kb["faults"]}
cls_c = {f["id"]: f["consequences"]["cmapss_turbofan"]["risk_class"] for f in kb["faults"]}
cls_b = {f["id"]: f["consequences"]["lithium_ion_cells"]["risk_class"] for f in kb["faults"]}
check(
    "faults with no decision-safe level (class I)",
    sorted(k for k, v in cls_c.items() if v == "I") == ["drift", "missing_mnar", "sensor_dropout"],
    True,
)
check("faults in classes I, II, III", [list(cls_c.values()).count(c) for c in ("I", "II", "III")], [3, 6, 3])
check(
    "limit of Gaussian noise, MCAR loss, desynchronisation, jitter",
    [limits[f]["tolerance_0.05"] for f in ["gaussian_noise", "missing_mcar", "channel_desync", "timestamp_jitter"]],
    [3, 4, 4, 5],
)
check("limits never fall when the tolerance is doubled", all(v["tolerance_0.10"] >= v["tolerance_0.05"] for v in limits.values()), True)
check("largest rise of a limit when the tolerance is doubled", max(v["tolerance_0.10"] - v["tolerance_0.05"] for v in limits.values()), 2)
check("faults in the same class on the cells as on C-MAPSS", sum(cls_c[k] == cls_b[k] for k in cls_c), 10)

failed = [r for r in results if not r[0]]
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
sys.exit(1 if failed else 0)
