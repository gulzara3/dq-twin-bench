"""Numbers and tables of the paper, computed from the released results.

Reads results/baseline.csv, results/sweep_main.csv, results/sweep_matched.csv and
results/training_meta.csv, and writes to results/derived/:

    paper_facts.json        every number quoted in the text and every table of the paper
    supplement_facts.json   the tables of Supplementary Material S1
    wilcoxon_cmapss.csv     the 144 paired tests with Holm-adjusted p-values

Usage:
    python analysis/paper_numbers.py             # writes the three files
    python analysis/paper_numbers.py --verbose   # also prints the intermediate tables

The script is kept close to the analysis session that produced the paper, so the
sections follow the order of the paper's tables.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERBOSE = "--verbose" in sys.argv
show = print if VERBOSE else (lambda *a, **k: None)


# ---------------------------------------------------------------- data
import pandas as pd, numpy as np, json, os

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
R = str(ROOT / "results")
base = pd.read_csv(f"{R}/baseline.csv")
main = pd.read_csv(f"{R}/sweep_main.csv")
mat = pd.read_csv(f"{R}/sweep_matched.csv")
meta = pd.read_csv(f"{R}/training_meta.csv")
for d in (base, main, mat):
    d["group"] = np.where(d.dataset.str.startswith("FD"), "C-MAPSS", "Battery")
show(main.shape, mat.shape, base.shape, meta.shape)
show(main.groupby(["scenario", "dataset"]).size().unstack())
show(meta.groupby(["scenario", "dataset"])[["best_val_rmse", "epochs_run", "train_seconds", "conformal_q"]].agg(["mean", "min", "max"]).round(2))
show("total training hours", round(meta.train_seconds.sum() / 3600, 2))
t1 = base.groupby(["scenario", "dataset", "model"])[["RMSE", "R2", "PICP", "MPIW", "FalseAlarmRate", "MissRate", "MaintCost"]].mean().round(3)
show(t1.loc["clean"])
show(base[base.scenario == "clean"].groupby("group")[["RMSE", "R2", "PICP", "MPIW", "FalseAlarmRate", "MissRate", "MaintCost"]].mean().round(3))
bd = np.load(ROOT / "data" / "processed" / "BATT_w30_cap125.npz")
show(
    {k: bd[k].shape for k in bd.files},
    "yte<=30:",
    int((bd["yte"] <= 30).sum()),
    "yte==125:",
    int((bd["yte"] >= 125).sum()),
    "ytr capped frac",
    round(float((bd["ytr"] >= 125).mean()), 3),
)

# ---------------------------------------------------------------- robustness index, rankings
from scipy import stats

FAULTS = [
    "gaussian_noise",
    "nongaussian_noise",
    "bias_offset",
    "drift",
    "missing_mcar",
    "missing_mar",
    "missing_mnar",
    "sensor_dropout",
    "timestamp_jitter",
    "channel_desync",
    "sampling_reduction",
    "concept_drift",
]
KEYS = ["dataset", "scenario", "model"]


def cri(sw, by):
    clean = base.groupby(KEYS)["RMSE"].mean().rename("clean").reset_index()
    g = sw.groupby(KEYS + ["group"] + by)["RMSE"].mean().reset_index().merge(clean, on=KEYS)
    g["CRI"] = g["RMSE"] / g["clean"]
    return g


def kendall_w(Rm):
    r = stats.rankdata(Rm, axis=1)
    m, n = r.shape
    return float(12 * ((r.sum(0) - m * (n + 1) / 2) ** 2).sum() / (m**2 * (n**3 - n)))


C0 = main[main.scenario == "clean"]
M0 = mat[mat.scenario == "clean"]
g = cri(C0, ["corruption"])
t2 = g.pivot_table(index="corruption", columns="dataset", values="CRI").reindex(FAULTS)
fd = ["FD001", "FD002", "FD003", "FD004"]
t2["CMAPSS"] = t2[fd].mean(axis=1)
t2["rank_C"] = t2["CMAPSS"].rank(ascending=False).astype(int)
t2["rank_B"] = t2["BATT"].rank(ascending=False).astype(int)
show(t2.round(3).sort_values("rank_C"))
bm = g.pivot_table(index="corruption", columns=["group", "model"], values="CRI").reindex(FAULTS)
show(bm.round(2))
blocks = g.pivot_table(index=["dataset", "model"], columns="corruption", values="CRI")[FAULTS]
show(
    "Kendall W all 15:",
    round(kendall_w(blocks.values), 3),
    "| C-MAPSS 12:",
    round(kendall_w(blocks.loc[fd].values), 3),
    "| BATT 3:",
    round(kendall_w(blocks.loc[["BATT"]].values), 3),
)
show("Spearman C-MAPSS mean vs BATT:", stats.spearmanr(t2["CMAPSS"], t2["BATT"]))
rk = blocks.rank(axis=1, ascending=False)
show("rank of each fault per dataset x model")
show(rk.astype(int).to_string())
top = blocks.apply(lambda r: ", ".join(r.sort_values(ascending=False).index[:2]), axis=1)
show(top.to_string())
gs = cri(C0, ["corruption", "severity"])
t3 = gs.groupby(["group", "corruption", "severity"])["CRI"].mean().unstack().reindex(FAULTS, level=1)
show(t3.round(3))
t3b = C0.groupby(["group", "corruption", "severity"])["pert_rms"].mean().unstack().reindex(FAULTS, level=1)
show(t3b.round(3))

# ---------------------------------------------------------------- matched-size experiment
gm = cri(M0, ["corruption", "direction", "rms", "n_channels"])
t4 = gm.groupby(["group", "n_channels", "corruption", "direction", "rms"])["CRI"].mean().unstack()
show(t4.round(3).to_string())
d = M0.groupby(["group", "n_channels", "corruption", "direction", "rms"])[["FalseAlarmRate", "MissRate", "PICP"]].mean()
show(d[d.index.get_level_values("rms") >= 0.5].round(3).unstack("rms").to_string())
ref = gm[gm.corruption == "gaussian_noise"].set_index(["dataset", "model", "n_channels", "rms"])["CRI"].rename("gaussian")
w = gm[gm.corruption.isin(["drift", "bias_offset", "nongaussian_noise"])].join(ref, on=["dataset", "model", "n_channels", "rms"])
w["ratio"] = w["CRI"] / w["gaussian"]
w["worse"] = w["ratio"] > 1
t4b = (
    w.groupby(["group", "corruption", "direction", "n_channels", "rms"])
    .agg(cells=("ratio", "size"), worse=("worse", "sum"), med=("ratio", "median"))
    .unstack("rms")
)
show(t4b.round(2).to_string())
# width ratio in matched design
cb = base.groupby(KEYS)[["MPIW"]].mean().rename(columns={"MPIW": "MPIW_clean"}).reset_index()
x = M0.groupby(KEYS + ["group", "corruption", "direction", "rms", "n_channels"])[["MPIW"]].mean().reset_index().merge(cb, on=KEYS)
x["wr"] = x.MPIW / x.MPIW_clean
show(x[x.rms >= 0.5].groupby(["group", "n_channels", "corruption", "direction", "rms"])["wr"].mean().unstack().round(3).to_string())

# ---------------------------------------------------------------- missingness, coverage, decisions, training scenarios
ms = C0[C0.corruption.str.startswith("missing")]
show(ms.groupby(["group", "corruption", "severity"])[["MissRate", "FalseAlarmRate", "PICP"]].mean().unstack("severity").round(3).to_string())
cb = base.groupby(KEYS)[["MPIW", "MaintCost"]].mean().rename(columns=lambda c: c + "_clean").reset_index()
x = (
    C0.groupby(KEYS + ["group", "corruption", "severity"])[["PICP", "MPIW", "FalseAlarmRate", "MissRate", "MaintCost"]]
    .mean()
    .reset_index()
    .merge(cb, on=KEYS)
)
x["wr"] = x.MPIW / x.MPIW_clean
x["cr"] = x.MaintCost / x.MaintCost_clean
show(x.groupby(["group", "corruption", "severity"])[["PICP"]].mean().unstack().reindex(FAULTS, level=1).round(3).to_string())
show(x.groupby(["group", "corruption", "severity"])[["wr"]].mean().unstack().reindex(FAULTS, level=1).round(3).to_string())
show(
    x[x.severity.isin([3, 5])]
    .groupby(["group", "corruption", "severity"])[["FalseAlarmRate", "MissRate", "cr"]]
    .mean()
    .unstack()
    .reindex(FAULTS, level=1)
    .round(3)
    .to_string()
)
show(
    "clean:", base[base.scenario == "clean"].groupby("group")[["PICP", "MPIW", "FalseAlarmRate", "MissRate", "MaintCost"]].mean().round(3).to_string()
)
# scenarios
g8 = cri(main, ["corruption"])
t8 = g8.groupby(["group", "scenario", "corruption"])["CRI"].mean().unstack("scenario").reindex(FAULTS, level=1)
show(t8.round(3).to_string())
# like-for-like: clean scenario restricted to the three scenario seeds
g8s = cri(main[main.train_seed.isin([42, 43, 44])], ["corruption"])
for grp in ["C-MAPSS", "Battery"]:
    s = t8.loc[grp]
    for sc in ["noise0.10", "noise0.25"]:
        show(
            grp, sc, "Spearman vs clean", round(stats.spearmanr(s["clean"], s[sc])[0], 3), "top2", list(s[sc].sort_values(ascending=False).index[:2])
        )
blk = g8.pivot_table(index=["scenario", "dataset", "model"], columns="corruption", values="CRI")[FAULTS]
for sc in ["clean", "noise0.10", "noise0.25"]:
    b_ = blk.loc[sc]
    show(
        sc,
        "Kendall W C-MAPSS",
        round(kendall_w(b_.loc[fd].values), 3),
        "| top-two = drift+MNAR in",
        int(sum(set(r.sort_values(ascending=False).index[:2]) == {"drift", "missing_mnar"} for _, r in b_.loc[fd].iterrows())),
        "of 12",
    )
key = main[main.corruption.isin(["drift", "missing_mnar", "gaussian_noise"]) & (main.severity == 5)]
show(key.groupby(["group", "scenario", "corruption"])[["RMSE", "PICP", "MissRate", "FalseAlarmRate"]].mean().round(3).to_string())
show(base.groupby(["group", "scenario"])[["RMSE", "PICP", "MPIW", "FalseAlarmRate", "MissRate"]].mean().round(3).to_string())

# ---------------------------------------------------------------- facts and tables of the paper
import json, itertools

OUTD = str(ROOT / "results" / "derived")
os.makedirs(OUTD, exist_ok=True)
NICE = dict(
    gaussian_noise="Gaussian noise",
    nongaussian_noise="Heavy-tailed noise",
    bias_offset="Calibration bias",
    drift="Calibration drift",
    missing_mcar="MCAR missingness",
    missing_mar="MAR missingness",
    missing_mnar="MNAR missingness",
    sensor_dropout="Sensor dropout",
    timestamp_jitter="Timestamp jitter",
    channel_desync="Channel desynchronisation",
    sampling_reduction="Sampling reduction",
    concept_drift="Regime shift",
)
CM = C0[C0.group == "C-MAPSS"]
BT = C0[C0.group == "Battery"]
bC = base[(base.scenario == "clean") & (base.group == "C-MAPSS")]
bB = base[(base.scenario == "clean") & (base.group == "Battery")]
MODELS = ["LSTM", "CNN", "Transformer"]
fd = ["FD001", "FD002", "FD003", "FD004"]
F = {}
T = {}
pm = lambda s, d: f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}"
# T4, T5
T["T4"] = [
    [ds if ds != "BATT" else "Li-ion cells", m_, pm(g.RMSE, 2), pm(g.MAE, 2), pm(g.R2, 2), f"{g.Score.mean():.0f} ± {g.Score.std(ddof=1):.0f}"]
    for ds in fd + ["BATT"]
    for m_ in MODELS
    for g in [base[(base.scenario == "clean") & (base.dataset == ds) & (base.model == m_)]]
]
T["T5"] = [
    [
        ds if ds != "BATT" else "Li-ion cells",
        m_,
        pm(g.PICP, 3),
        pm(g.MPIW, 1),
        pm(g.FalseAlarmRate, 3),
        pm(g.MissRate, 3),
        f"{g.MaintCost.mean():.0f} ± {g.MaintCost.std(ddof=1):.0f}",
    ]
    for ds in fd + ["BATT"]
    for m_ in MODELS
    for g in [base[(base.scenario == "clean") & (base.dataset == ds) & (base.model == m_)]]
]
cl = base[base.scenario == "clean"].groupby(["dataset", "model"])
F["clean_rmse_sd_range_C"] = [
    round(float(bC.groupby(["dataset", "model"]).RMSE.std(ddof=1).min()), 2),
    round(float(bC.groupby(["dataset", "model"]).RMSE.std(ddof=1).max()), 2),
]
F["clean_rmse_mean_range_C"] = [
    round(float(bC.groupby(["dataset", "model"]).RMSE.mean().min()), 2),
    round(float(bC.groupby(["dataset", "model"]).RMSE.mean().max()), 2),
]
F["clean_picp_range_C"] = [
    round(float(bC.groupby(["dataset", "model"]).PICP.mean().min()), 3),
    round(float(bC.groupby(["dataset", "model"]).PICP.mean().max()), 3),
]
for nm, b_ in [("C", bC), ("B", bB)]:
    F["clean_" + nm] = {k: round(float(b_[k].mean()), 3) for k in ["RMSE", "R2", "PICP", "MPIW", "FalseAlarmRate", "MissRate"]}
    F["clean_" + nm]["cost_pooled_mean"] = round(float(b_.MaintCost.mean()), 1)
mc = meta[meta.scenario == "clean"]
F["train"] = dict(
    n_models=len(meta),
    n_clean=len(mc),
    epochs=[int(mc.epochs_run.min()), int(mc.epochs_run.max()), round(float(mc.epochs_run.mean()), 1)],
    q=[round(float(mc.conformal_q.min()), 2), round(float(mc.conformal_q.max()), 2), round(float(mc.conformal_q.mean()), 2)],
    q_C=[
        round(float(mc[mc.dataset != "BATT"].conformal_q.min()), 2),
        round(float(mc[mc.dataset != "BATT"].conformal_q.max()), 2),
        round(float(mc[mc.dataset != "BATT"].conformal_q.mean()), 2),
    ],
    hours_all=round(float(meta.train_seconds.sum() / 3600), 2),
    hours_clean=round(float(mc.train_seconds.sum() / 3600), 2),
    qmax_row=mc.loc[mc.conformal_q.idxmax(), ["dataset", "model", "train_seed", "conformal_q"]].tolist(),
)
T["S4"] = [
    [
        ds if ds != "BATT" else "Li-ion cells",
        m_,
        f"{g.epochs_run.min()} to {g.epochs_run.max()}",
        pm(g.best_val_rmse, 2),
        f"{g.conformal_q.min():.2f} to {g.conformal_q.max():.2f}",
        f"{g.train_seconds.mean():.0f}",
    ]
    for ds in fd + ["BATT"]
    for m_ in MODELS
    for g in [mc[(mc.dataset == ds) & (mc.model == m_)]]
]
# T6
gC = cri(CM, ["corruption"])
gC5 = cri(CM[CM.severity == 5], ["corruption"])
a = gC.groupby(["corruption", "model"]).CRI.mean().unstack()[MODELS]
a["Mean"] = a.mean(axis=1)
a5 = gC5.groupby(["corruption", "model"]).CRI.mean().unstack()[MODELS]
a5["Mean"] = a5.mean(axis=1)
ORDER = a["Mean"].sort_values(ascending=False).index.tolist()
F["ORDER"] = ORDER
T["T6"] = [[NICE[f]] + [f"{v:.2f}" for v in a.loc[f]] + [f"{v:.2f}" for v in a5.loc[f]] for f in ORDER]
F["cri_arch"] = {f: {m_: round(float(a.loc[f, m_]), 2) for m_ in MODELS + ["Mean"]} for f in ORDER}
F["cri5_arch"] = {f: {m_: round(float(a5.loc[f, m_]), 2) for m_ in MODELS + ["Mean"]} for f in ORDER}
F["mean_cri_over_faults"] = {m_: round(float(a[m_].mean()), 2) for m_ in MODELS}
sub = gC.groupby(["corruption", "dataset"]).CRI.mean().unstack()[fd]
gB = cri(BT, ["corruption"])
bcol = gB.groupby("corruption").CRI.mean()
T["TA1"] = [[NICE[f]] + [f"{sub.loc[f, s]:.2f}" for s in fd] + [f"{bcol[f]:.2f}"] for f in ORDER]
F["spearman_subsets_min"] = round(float(min(stats.spearmanr(sub[x], sub[y])[0] for x, y in itertools.combinations(fd, 2))), 3)
blkC = gC.pivot_table(index=["dataset", "model"], columns="corruption", values="CRI")[FAULTS]
rkC = blkC.rank(axis=1, ascending=False)
F["rank"] = dict(
    drift_first=int((rkC["drift"] == 1).sum()),
    mnar_first=int((rkC["missing_mnar"] == 1).sum()),
    top2_drift_mnar=int(((rkC["drift"] <= 2) & (rkC["missing_mnar"] <= 2)).sum()),
    gauss_rank_pooled=int(a["Mean"].rank(ascending=False)["gaussian_noise"]),
    kendall_C=round(kendall_w(blkC.values), 3),
    kendall_all=round(kendall_w(blocks.values), 3),
    spearman_C_B=round(float(stats.spearmanr(a["Mean"].reindex(FAULTS), bcol.reindex(FAULTS))[0]), 3),
    drift_max_subset=[sub.loc["drift"].idxmax(), round(float(sub.loc["drift"].max()), 2)],
)
# severity tables
gs = cri(CM, ["corruption", "severity"])
cs = gs.groupby(["corruption", "severity"]).CRI.mean().unstack()
cs_arch = gs.groupby(["corruption", "severity", "model"]).CRI.mean().unstack()
F["cri_sev"] = {f: [round(float(v), 2) for v in cs.loc[f]] for f in ORDER}
F["first_sev_above_1.1"] = {f: (int(cs.loc[f][cs.loc[f] > 1.1].index.min()) if (cs.loc[f] > 1.1).any() else None) for f in ORDER}
r2 = CM.groupby(["corruption", "severity"]).R2.mean().unstack()
F["r2_neg_sev5"] = [f for f in ORDER if r2.loc[f, 5] < 0]
F["r2_sev5"] = {f: round(float(r2.loc[f, 5]), 2) for f in ORDER}
px = CM.groupby(["corruption", "severity"])[["PICP", "MissRate", "FalseAlarmRate"]].mean()
cbm = bC.groupby(KEYS)[["MPIW", "MaintCost"]].mean().rename(columns=lambda c: c + "_clean").reset_index()
xx = CM.groupby(KEYS + ["corruption", "severity"])[["MPIW"]].mean().reset_index().merge(cbm, on=KEYS)
xx["wr"] = xx.MPIW / xx.MPIW_clean
wr = xx.groupby(["corruption", "severity"]).wr.mean().unstack()
cost = CM.groupby(["corruption", "severity"]).MaintCost.mean().unstack() / bC.MaintCost.mean()
T["T7"] = [
    [str(s)]
    + sum(
        [
            [f"{cs.loc[f, s]:.2f}", f'{px.loc[(f, s), "PICP"]:.3f}', f'{px.loc[(f, s), "MissRate"]:.3f}']
            for f in ["missing_mcar", "missing_mar", "missing_mnar"]
        ],
        [],
    )
    for s in range(1, 6)
]
T["T8"] = [["Clean input"] + [f"{bC.PICP.mean():.3f}"] * 3 + ["1.00"] * 3] + [
    [NICE[f]] + [f'{px.loc[(f, s), "PICP"]:.3f}' for s in (1, 3, 5)] + [f"{wr.loc[f, s]:.2f}" for s in (1, 3, 5)] for f in ORDER
]
T["T9"] = [
    ["Clean input", f"{bC.FalseAlarmRate.mean():.3f}", f"{bC.MissRate.mean():.3f}", "1.00"] * 1
    + [f"{bC.FalseAlarmRate.mean():.3f}", f"{bC.MissRate.mean():.3f}", "1.00"]
] + [
    [NICE[f]] + sum([[f'{px.loc[(f, s), "FalseAlarmRate"]:.3f}', f'{px.loc[(f, s), "MissRate"]:.3f}', f"{cost.loc[f, s]:.2f}"] for s in (3, 5)], [])
    for f in ORDER
]
F["picp_sev"] = {f: [round(float(px.loc[(f, s), "PICP"]), 3) for s in range(1, 6)] for f in ORDER}
F["wr_sev"] = {f: [round(float(v), 2) for v in wr.loc[f]] for f in ORDER}
F["mr_sev"] = {f: [round(float(px.loc[(f, s), "MissRate"]), 3) for s in range(1, 6)] for f in ORDER}
F["far_sev"] = {f: [round(float(px.loc[(f, s), "FalseAlarmRate"]), 3) for s in range(1, 6)] for f in ORDER}
F["cost_sev"] = {f: [round(float(v), 2) for v in cost.loc[f]] for f in ORDER}
F["spearman_picp_cri"] = round(
    float(stats.spearmanr(cs.values.ravel(), CM.groupby(["corruption", "severity"]).PICP.mean().unstack().reindex(cs.index).values.ravel())[0]), 3
)
# per-subset cost ratios at severity 5
cst = CM[CM.severity == 5].groupby(["corruption", "dataset"]).MaintCost.mean().unstack() / bC.groupby("dataset").MaintCost.mean()
F["cost5_subset"] = {f: {s: round(float(cst.loc[f, s]), 1) for s in fd} for f in ["missing_mnar", "drift", "sensor_dropout"]}
F["clean_cost_per_engine"] = {s: round(float(bC[bC.dataset == s].MaintCost.mean() / n), 2) for s, n in zip(fd, [100, 259, 100, 248])}
# MNAR min miss rate over 12 combos from severity 3; score factor
mn = CM[(CM.corruption == "missing_mnar")].groupby(["severity", "dataset", "model"]).MissRate.mean().unstack("severity")
F["mnar_min_mr"] = {int(s): round(float(mn[s].min()), 3) for s in mn.columns}
sc = (
    CM[(CM.severity == 3) & (CM.corruption == "missing_mnar")].groupby(["dataset", "model"]).Score.mean()
    / bC.groupby(["dataset", "model"]).Score.mean()
)
F["mnar_score_factor_median_s3"] = round(float(sc.median()), 1)
# Wilcoxon
rows = []
for (ds, f), sb in C0[C0.severity == 3].groupby(["dataset", "corruption"]):
    pv = sb.pivot_table(index=["train_seed", "inj_seed"], columns="model", values="RMSE")
    for x, y in [("LSTM", "CNN"), ("LSTM", "Transformer"), ("CNN", "Transformer")]:
        dl = pv[x] - pv[y]
        p = stats.wilcoxon(pv[x], pv[y]).pvalue if (dl != 0).any() else 1.0
        rows.append(dict(dataset=ds, corruption=f, a=x, b=y, n=len(pv), lower=x if pv[x].mean() < pv[y].mean() else y, p=p))
W = pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    adj[o] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]), 1.0)
    return adj


WC = W[W.dataset != "BATT"].copy()
WC["ph"] = holm(WC.p)
WC["sig"] = WC.ph < 0.05
T["T10"] = [
    [
        f"{x} and {y}",
        f"{int((g.p < 0.05).sum())} of {len(g)}",
        f"{int(g.sig.sum())} of {len(g)}",
        str(int((g.sig & (g.lower == x)).sum())),
        str(int((g.sig & (g.lower == y)).sum())),
    ]
    for (x, y), g in [((x, y), WC[(WC.a == x) & (WC.b == y)]) for x, y in [("LSTM", "CNN"), ("LSTM", "Transformer"), ("CNN", "Transformer")]]
] + [["All pairs", f"{int((WC.p < 0.05).sum())} of {len(WC)}", f"{int(WC.sig.sum())} of {len(WC)}", "", ""]]
F["wilcoxon"] = dict(
    n=len(WC),
    raw=int((WC.p < 0.05).sum()),
    holm=int(WC.sig.sum()),
    lower={m_: int((WC.sig & (WC.lower == m_)).sum()) for m_ in MODELS},
    npairs=int(WC.n.iloc[0]),
)
WC.to_csv(f"{OUTD}/wilcoxon_cmapss.csv", index=False)
best = CM[CM.severity == 3].groupby(["dataset", "corruption", "model"]).RMSE.mean().unstack().idxmin(axis=1).value_counts()
F["best_abs_s3"] = {k: int(v) for k, v in best.items()}
cv = (
    C0[C0.severity == 3].groupby(["group", "dataset", "model", "train_seed", "corruption"]).RMSE.agg(lambda x: x.std(ddof=1) / x.mean()).reset_index()
)
F["seed_cv_C"] = {f: round(float(100 * cv[(cv.group == "C-MAPSS") & (cv.corruption == f)].RMSE.mean()), 1) for f in ORDER}
# battery tables
gBs = cri(BT, ["corruption", "severity"]).groupby(["corruption", "severity"]).CRI.mean().unstack()
pB = BT.groupby(["corruption", "severity"])[["PICP", "MissRate", "FalseAlarmRate"]].mean()
rkB = bcol.rank(ascending=False).astype(int)
rkCm = a["Mean"].rank(ascending=False).astype(int)
T["T14"] = [
    [
        NICE[f],
        f"{bcol[f]:.2f}",
        str(rkB[f]),
        str(rkCm[f]),
        f"{gBs.loc[f, 5]:.2f}",
        f'{pB.loc[(f, 5), "PICP"]:.3f}',
        f'{pB.loc[(f, 5), "FalseAlarmRate"]:.3f}',
        f'{pB.loc[(f, 5), "MissRate"]:.3f}',
    ]
    for f in bcol.sort_values(ascending=False).index
]
F["batt"] = dict(
    cri={f: round(float(bcol[f]), 2) for f in FAULTS},
    cri5={f: round(float(gBs.loc[f, 5]), 2) for f in FAULTS},
    mr={f: [round(float(pB.loc[(f, s), "MissRate"]), 3) for s in range(1, 6)] for f in FAULTS},
    picp5={f: round(float(pB.loc[(f, 5), "PICP"]), 3) for f in FAULTS},
)
for k in [
    "clean_C",
    "clean_B",
    "clean_rmse_sd_range_C",
    "clean_rmse_mean_range_C",
    "clean_picp_range_C",
    "train",
    "mean_cri_over_faults",
    "spearman_subsets_min",
    "rank",
    "first_sev_above_1.1",
    "r2_neg_sev5",
    "spearman_picp_cri",
    "cost5_subset",
    "clean_cost_per_engine",
    "mnar_min_mr",
    "mnar_score_factor_median_s3",
    "wilcoxon",
    "best_abs_s3",
    "seed_cv_C",
]:
    show(k, F[k])
show("ORDER", ORDER)
show(
    "cost_sev drift",
    F["cost_sev"]["drift"],
    "mnar",
    F["cost_sev"]["missing_mnar"],
    "mar",
    F["cost_sev"]["missing_mar"],
    "dropout",
    F["cost_sev"]["sensor_dropout"],
    "bias",
    F["cost_sev"]["bias_offset"],
    "regime",
    F["cost_sev"]["concept_drift"],
)
for k in ["T6", "T10", "T14", "TA1"]:
    show(k)
    [show("  ", r) for r in T[k]]


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


# ---------------------------------------------------------------- matched-size and noisy-record tables
MC_, MB_ = M0[M0.group == "C-MAPSS"], M0[M0.group == "Battery"]
gmm = cri(M0, ["corruption", "direction", "rms", "n_channels"])
t4c = gmm.groupby(["group", "corruption", "direction", "n_channels", "rms"]).CRI.mean()
ROWS = [
    ("gaussian_noise", "none", "Gaussian noise", "n/a"),
    ("nongaussian_noise", "none", "Heavy-tailed noise", "n/a"),
    ("bias_offset", "toward_failure", "Calibration bias", "toward failure"),
    ("bias_offset", "away_from_failure", "Calibration bias", "away from failure"),
    ("bias_offset", "mixed", "Calibration bias", "mixed"),
    ("drift", "toward_failure", "Calibration drift", "toward failure"),
    ("drift", "away_from_failure", "Calibration drift", "away from failure"),
    ("drift", "mixed", "Calibration drift", "mixed"),
]
T["T11"] = [[nm, dr] + [f'{t4c[("C-MAPSS", f, d_, k, r)]:.2f}' for k in (1, 3, 14) for r in (0.25, 0.5, 1.0)] for f, d_, nm, dr in ROWS]
cbm_all = base[base.scenario == "clean"].groupby(KEYS)[["MPIW"]].mean().rename(columns={"MPIW": "MPIW_clean"}).reset_index()
xm = M0.groupby(KEYS + ["group", "corruption", "direction", "rms", "n_channels"])[["MPIW"]].mean().reset_index().merge(cbm_all, on=KEYS)
xm["wr"] = xm.MPIW / xm.MPIW_clean
wrm = xm.groupby(["group", "corruption", "direction", "n_channels", "rms"]).wr.mean()
om = M0.groupby(["group", "corruption", "direction", "n_channels", "rms"])[["FalseAlarmRate", "MissRate", "PICP"]].mean()


def orow(grp, f, d_, k):
    key = (grp, f, d_, k, 1.0)
    return [
        f"{t4c[key]:.2f}",
        f'{om.loc[key, "FalseAlarmRate"]:.3f}',
        f'{om.loc[key, "MissRate"]:.3f}',
        f'{om.loc[key, "PICP"]:.3f}',
        f"{wrm[key]:.2f}",
    ]


T["T12"] = [[nm, dr] + orow("C-MAPSS", f, d_, 14) + orow("Battery", f, d_, 7) for f, d_, nm, dr in ROWS]
T["S_matched_full"] = [
    [grp, nm, dr, str(k)] + [f"{t4c[(grp, f, d_, k, r)]:.2f}" for r in (0.05, 0.1, 0.25, 0.5, 1.0)]
    for grp, ks in [("C-MAPSS", (1, 3, 14)), ("Battery", (1, 7))]
    for k in ks
    for f, d_, nm, dr in ROWS
]
# wins against Gaussian noise
ref = gmm[gmm.corruption == "gaussian_noise"].set_index(["dataset", "model", "n_channels", "rms"]).CRI.rename("g")
ww = gmm[gmm.corruption.isin(["drift", "bias_offset"])].join(ref, on=["dataset", "model", "n_channels", "rms"])
ww["worse"] = ww.CRI > ww.g
wins = ww.groupby(["group", "corruption", "direction", "n_channels", "rms"]).worse.sum()
F["wins_drift_C"] = {
    d_: {str(k): [int(wins[("C-MAPSS", "drift", d_, k, r)]) for r in (0.05, 0.1, 0.25, 0.5, 1.0)] for k in (1, 3, 14)}
    for d_ in ["toward_failure", "away_from_failure", "mixed"]
}
F["wins_bias_C"] = {
    d_: {str(k): [int(wins[("C-MAPSS", "bias_offset", d_, k, r)]) for r in (0.05, 0.1, 0.25, 0.5, 1.0)] for k in (1, 3, 14)}
    for d_ in ["toward_failure", "away_from_failure", "mixed"]
}
F["wins_drift_B"] = {
    d_: {str(k): [int(wins[("Battery", "drift", d_, k, r)]) for r in (0.05, 0.1, 0.25, 0.5, 1.0)] for k in (1, 7)}
    for d_ in ["toward_failure", "away_from_failure", "mixed"]
}
# smallest drift size that beats the largest Gaussian noise, all channels, per cell
big = gmm[(gmm.corruption == "gaussian_noise") & (gmm.rms == 1.0)].set_index(["dataset", "model", "n_channels"]).CRI.rename("g1")
dz = gmm[(gmm.corruption == "drift") & (gmm.direction == "toward_failure")].join(big, on=["dataset", "model", "n_channels"])
F["drift_toward_beats_noise1.0"] = {
    str(k): {
        str(r): int(
            (
                (dz[(dz.group == "C-MAPSS") & (dz.n_channels == k) & (dz.rms == r)].CRI)
                > (dz[(dz.group == "C-MAPSS") & (dz.n_channels == k) & (dz.rms == r)].g1)
            ).sum()
        )
        for r in (0.25, 0.5)
    }
    for k in (1, 3, 14)
}
# scenarios, like-for-like on seeds 42-44
m3 = main[main.train_seed.isin([42, 43, 44])]
b3 = base[base.train_seed.isin([42, 43, 44])]
cl3 = b3.groupby(KEYS).RMSE.mean().rename("clean").reset_index()
g3 = m3.groupby(KEYS + ["group", "corruption"]).RMSE.mean().reset_index().merge(cl3, on=KEYS)
g3["CRI"] = g3.RMSE / g3.clean
s3t = g3.groupby(["group", "scenario", "corruption"]).CRI.mean().unstack("scenario")
SC = ["clean", "noise0.10", "noise0.25"]
T["T13"] = [[NICE[f]] + [f'{s3t.loc[("C-MAPSS", f), s]:.2f}' for s in SC] + [f'{s3t.loc[("Battery", f), s]:.2f}' for s in SC] for f in ORDER]
blk3 = g3.pivot_table(index=["scenario", "dataset", "model"], columns="corruption", values="CRI")[FAULTS]
F["scen"] = {}
for s in SC:
    bb = blk3.loc[s]
    rk = bb.loc[fd].rank(axis=1, ascending=False)
    F["scen"][s] = dict(
        kendall_C=round(kendall_w(bb.loc[fd].values), 3),
        top2=int(((rk["drift"] <= 2) & (rk["missing_mnar"] <= 2)).sum()),
        drift_first=int((rk["drift"] == 1).sum()),
        spearman_C=round(float(stats.spearmanr(s3t.loc["C-MAPSS"]["clean"], s3t.loc["C-MAPSS"][s])[0]), 3),
        spearman_B=round(float(stats.spearmanr(s3t.loc["Battery"]["clean"], s3t.loc["Battery"][s])[0]), 3),
        gauss_rank_C=int(s3t.loc["C-MAPSS"][s].rank(ascending=False)["gaussian_noise"]),
    )
k5 = (
    m3[(m3.severity == 5) & m3.corruption.isin(["drift", "missing_mnar", "gaussian_noise"])]
    .groupby(["group", "scenario", "corruption"])[["PICP", "MissRate", "FalseAlarmRate"]]
    .mean()
    .round(3)
)
F["scen_key5"] = {f"{a_}|{b_}|{c_}": r.tolist() for (a_, b_, c_), r in k5.iterrows()}
F["scen_clean"] = {
    f"{a_}|{b_}": r.round(3).tolist()
    for (a_, b_), r in b3.groupby(["group", "scenario"])[["RMSE", "PICP", "MPIW", "FalseAlarmRate", "MissRate"]].mean().iterrows()
}
F["counts"] = dict(
    main_clean=int(len(C0)),
    main_C=int(len(CM)),
    main_B=int(len(BT)),
    matched=int(len(M0)),
    matched_C=int(len(MC_)),
    matched_B=int(len(MB_)),
    noisy=int((main.scenario != "clean").sum()),
    total=int(len(main) + len(mat)),
    baselines=int(len(base)),
)
for k in ["wins_drift_C", "wins_bias_C", "wins_drift_B", "drift_toward_beats_noise1.0", "scen", "scen_key5", "scen_clean", "counts"]:
    show(k, _py(F[k]))
for k in ["T11", "T12", "T13"]:
    show(k)
    [show("  ", r) for r in T[k]]

# ---------------------------------------------------------------- tables of the supplement
TS = {}


def pooled_rows(D_, b_):
    g_ = cri(D_, ["corruption", "severity"]).groupby(["corruption", "severity"]).CRI.mean()
    p_ = D_.groupby(["corruption", "severity"])[["PICP", "FalseAlarmRate", "MissRate"]].mean()
    cbm_ = b_.groupby(KEYS)[["MPIW"]].mean().rename(columns={"MPIW": "MPIW_clean"}).reset_index()
    x_ = D_.groupby(KEYS + ["corruption", "severity"])[["MPIW"]].mean().reset_index().merge(cbm_, on=KEYS)
    x_["wr"] = x_.MPIW / x_.MPIW_clean
    w__ = x_.groupby(["corruption", "severity"]).wr.mean()
    c__ = D_.groupby(["corruption", "severity"]).MaintCost.mean() / b_.MaintCost.mean()
    order_ = g_.groupby("corruption").mean().sort_values(ascending=False).index
    return [
        [
            NICE[f] if s == 1 else "",
            str(s),
            f"{g_[(f, s)]:.2f}",
            f'{p_.loc[(f, s), "PICP"]:.3f}',
            f"{w__[(f, s)]:.2f}",
            f'{p_.loc[(f, s), "FalseAlarmRate"]:.3f}',
            f'{p_.loc[(f, s), "MissRate"]:.3f}',
            f"{c__[(f, s)]:.2f}",
        ]
        for f in order_
        for s in range(1, 6)
    ]


TS["S2"] = pooled_rows(CM, bC)
TS["S8"] = pooled_rows(BT, bB)
g_all = cri(C0, ["corruption"]).pivot_table(index="corruption", columns=["dataset", "model"], values="CRI")
TS["S3"] = [[NICE[f]] + [f"{g_all.loc[f, (ds, m_)]:.2f}" for ds in fd + ["BATT"] for m_ in MODELS] for f in ORDER]
TS["S4"] = T["S4"]
rows = []
for ds in fd:
    for k_, f in enumerate(ORDER):
        r_ = [ds if k_ == 0 else "", NICE[f]]
        for x_, y_ in [("LSTM", "CNN"), ("LSTM", "Transformer"), ("CNN", "Transformer")]:
            w_ = WC[(WC.dataset == ds) & (WC.corruption == f) & (WC.a == x_) & (WC.b == y_)].iloc[0]
            ptxt = "<0.001" if w_.ph < 0.001 else f"{w_.ph:.3f}"
            r_.append(f"{w_.lower} ({ptxt})" if w_.sig else f"n.s. ({ptxt})")
        rows.append(r_)
TS["S5"] = rows
TS["S6"] = T["S_matched_full"]
allb = base.groupby(["group", "scenario"])[["RMSE", "PICP", "MPIW", "FalseAlarmRate", "MissRate"]].mean()
b3g = base[base.train_seed.isin([42, 43, 44])].groupby(["group", "scenario"])[["RMSE", "PICP", "MPIW", "FalseAlarmRate", "MissRate"]].mean()
k5b = (
    m3[(m3.severity == 5) & m3.corruption.isin(["drift", "missing_mnar", "gaussian_noise"])]
    .groupby(["group", "scenario", "corruption"])[["PICP", "FalseAlarmRate", "MissRate"]]
    .mean()
)
SCN = {"clean": "None", "noise0.10": "0.10", "noise0.25": "0.25"}
GN = {"C-MAPSS": "C-MAPSS", "Battery": "Li-ion cells"}
TS["S7"] = [
    [
        GN[g_] if s_ == "clean" else "",
        SCN[s_],
        f'{b3g.loc[(g_, s_), "RMSE"]:.2f}',
        f'{b3g.loc[(g_, s_), "PICP"]:.3f}',
        f'{b3g.loc[(g_, s_), "MPIW"]:.1f}',
    ]
    + [
        f"{k5b.loc[(g_, s_, f), c_]:.3f}"
        for f, c_ in [
            ("drift", "PICP"),
            ("drift", "FalseAlarmRate"),
            ("drift", "MissRate"),
            ("missing_mnar", "PICP"),
            ("missing_mnar", "MissRate"),
            ("gaussian_noise", "PICP"),
        ]
    ]
    for g_ in ["C-MAPSS", "Battery"]
    for s_ in SC
]
json.dump(_py(TS), open(f"{OUTD}/supplement_facts.json", "w"), indent=1)
for k_ in TS:
    show(k_, len(TS[k_]), TS[k_][0], TS[k_][-1])
show(TS["S7"])

json.dump(_py(dict(F=F, T=T)), open(f"{OUTD}/paper_facts.json", "w"), indent=1)
if __name__ == "__main__":
    print("written to results/derived: paper_facts.json (%d facts, %d tables), supplement_facts.json, wilcoxon_cmapss.csv" % (len(F), len(T)))
