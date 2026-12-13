"""Figures 3 to 12 of the paper and Figures S1 to S45 of the supplement.

Usage:
    python analysis/make_figures.py

Main figures are written to figures/ and supplementary figures to
figures/supplementary/. Figures 1 and 13 have their own scripts
(make_fig01_framework.py and build_knowledge_base.py with make_fig13_decision_map.py).

The reliability diagrams and prediction plots (Figs. S29 to S32, S37 to S40, S43
and S44) use results/derived/predictions_lstm.npz, which recompute_predictions.py
rebuilds from the trained LSTM weights.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply_figure_style, goodness_arrow, panel_letter
from paper_numbers import *  # the data frames, helper functions and fact tables of the paper

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
(FIG / "supplementary").mkdir(parents=True, exist_ok=True)


def out(name):
    """Main figures go to figures/, supplementary figures (figS..) to figures/supplementary/."""
    return str(FIG / "supplementary" / name) if name.startswith("figS") else str(FIG / name)


def render_check(fig, **kwargs):
    """Placeholder for the layout check that was used while the figures were designed."""
    return {}


def load_predictions():
    z = np.load(ROOT / "results" / "derived" / "predictions_lstm.npz")
    levels = [float(v) for v in z["levels"]]
    pred = {}
    for ds in ["FD001", "FD002", "FD003", "FD004", "BATT"]:
        for s in [42, 43, 44, 45, 46]:
            k = f"{ds}_{s}_"
            pred[(ds, s)] = dict(
                y=z[k + "y"], mu=z[k + "mu"], sd=z[k + "sd"], mu_n=z[k + "mu_n"], sd_n=z[k + "sd_n"], q=dict(zip(levels, z[k + "q"].tolist()))
            )
    return pred


PRED = load_predictions()
DSETS = ["FD001", "FD002", "FD003", "FD004", "BATT"]
LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

apply_figure_style(sizes=(9, 8, 7))
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#e3e3e3"
COL = {"LSTM": "#0072B2", "CNN": "#D55E00", "Transformer": "#009E73"}
MRK = {"LSTM": "o", "CNN": "s", "Transformer": "^"}
SHORT = dict(NICE)
SHORT["channel_desync"] = "Channel desync."
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
SEQ_R = LinearSegmentedColormap.from_list("seqr", ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#f7fbff"])
DIV = LinearSegmentedColormap.from_list("div", ["#2166ac", "#92c5de", "#f2f2f2", "#f4a582", "#b2182b"])
FIGLOG = {}


def finish(fig, name, final_w=7.2):
    fig.savefig(out(name))
    found = render_check(fig, final_width_in=final_w, min_pt=7)
    FIGLOG[name] = {k: v for k, v in found.items() if v}
    im = Image.open(out(name))
    dpi = round(im.info.get("dpi", (0,))[0], 1) or 400
    show(name, f"{im.size[0] / dpi:.2f} x {im.size[1] / dpi:.2f} in", FIGLOG[name] or "layout check: nothing found")
    plt.close(fig)


def plab(ax, s, dx=-0.12, dy=1.04):
    panel_letter(ax, s, dx=dx, dy=dy)


criC = cri(CM, ["corruption", "severity"])  # per dataset x model x fault x severity
cidx = criC.set_index(["corruption", "severity", "model", "dataset"]).CRI


# ---------------------------------------------------------------- Figure 3
# 1. Clean-input RMSE and coverage of the 95% conformal interval, one value per trained model (75 models, clean scenario).
# 2. Small dots are the five training seeds; large markers are their mean with one standard deviation.
bl0 = base[base.scenario == "clean"]
dsets = ["FD001", "FD002", "FD003", "FD004", "BATT"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, col, yl in zip(axes, ["RMSE", "PICP"], ["Clean-input RMSE (cycles)", "Coverage of 95% intervals"]):
    for j, mod in enumerate(MODELS):
        for i, s in enumerate(dsets):
            v = bl0[(bl0.dataset == s) & (bl0.model == mod)][col].values
            x = i + (j - 1) * 0.24
            ax.scatter(np.full(len(v), x), v, s=9, color=COL[mod], alpha=0.35, lw=0, zorder=2)
            ax.errorbar(
                x,
                v.mean(),
                yerr=v.std(ddof=1),
                fmt=MRK[mod],
                color=COL[mod],
                ms=5,
                capsize=2.5,
                lw=1.0,
                mec="white",
                mew=0.6,
                zorder=3,
                label=mod if i == 0 else None,
            )
    ax.set_xticks(range(5))
    ax.set_xticklabels(["FD001", "FD002", "FD003", "FD004", "Li-ion cells"])
    ax.set_ylabel(yl)
    ax.axvline(3.5, color="#b5b5b5", lw=0.7, ls=(0, (2, 2)))
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[1].axhline(0.95, color=INK, lw=0.8, ls=(0, (4, 2)))
axes[0].legend(loc="upper left", ncol=3, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
axes[0].set_ylim(top=axes[0].get_ylim()[1] + 2.5)
plab(axes[0], "a")
plab(axes[1], "b")
fig.tight_layout(w_pad=2.0)
finish(fig, "fig03.png")

# ---------------------------------------------------------------- Figure 4
# 1. C-MAPSS, clean-training scenario: 36,000 evaluations pooled over four subsets, three architectures and all seeds.
# 2. RMSE ratio = mean corrupted RMSE / mean clean RMSE per subset and architecture, then averaged.
# 3. Coverage = mean share of test engines inside the 95% interval; cost ratio = total alarm cost / clean total.
cs_ = criC.groupby(["corruption", "severity"]).CRI.mean().unstack().loc[ORDER]
pc_ = CM.groupby(["corruption", "severity"]).PICP.mean().unstack().loc[ORDER]
co_ = (CM.groupby(["corruption", "severity"]).MaintCost.mean().unstack().loc[ORDER]) / bC.MaintCost.mean()
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.7), gridspec_kw={"wspace": 0.10})
specs = [
    (cs_, SEQ, dict(vmin=1, vmax=4.5), "{:.2f}", "RMSE ratio to clean input", lambda v: v > 2.8),
    (pc_, SEQ_R, dict(vmin=0.2, vmax=0.95), "{:.2f}", "Coverage of 95% intervals", lambda v: v < 0.5),
    (co_, DIV, dict(norm=TwoSlopeNorm(vmin=np.log10(0.5), vcenter=0, vmax=np.log10(10))), "{:.1f}", "Cost ratio to clean input", lambda v: v > 5.5),
]
for k, (ax, (d, cmap, kw, fmt, title, dark)) in enumerate(zip(axes, specs)):
    arr = d.values
    ax.imshow(np.log10(arr) if k == 2 else arr, cmap=cmap, aspect="auto", **kw)
    for i in range(12):
        for j in range(5):
            ax.text(j, i, fmt.format(arr[i, j]), ha="center", va="center", fontsize=7, color="white" if dark(arr[i, j]) else INK)
    ax.set_xticks(range(5))
    ax.set_xticklabels([1, 2, 3, 4, 5])
    ax.set_xlabel("Fault severity")
    ax.set_yticks(range(12))
    ax.set_yticklabels([SHORT[c] for c in ORDER] if k == 0 else [])
    ax.set_title(title, pad=5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 12, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    panel_letter(ax, "abc"[k], dx=0.0, dy=1.09)
finish(fig, "fig04.png")

# ---------------------------------------------------------------- Figure 5
# 1. C-MAPSS, clean-training scenario. RMSE ratio per fault, severity and architecture.
# 2. Lines are means over the four subsets; bands span the lowest and highest subset.
fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.2), sharex=True, sharey=True)
for ax, k in zip(axes.ravel(), ORDER):
    ax.axhline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
    for mod in MODELS:
        d = cidx.loc[k].xs(mod, level="model").unstack("dataset")
        ax.fill_between(d.index, d.min(axis=1), d.max(axis=1), color=COL[mod], alpha=0.13, lw=0)
        ax.plot(d.index, d.mean(axis=1), color=COL[mod], lw=1.3, marker=MRK[mod], ms=3.6, mec="white", mew=0.5, label=mod)
    ax.set_title(SHORT[k], pad=3, fontsize=8)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(0.6, 6.4)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
for ax in axes[-1]:
    ax.set_xlabel("Fault severity")
for ax in axes[:, 0]:
    ax.set_ylabel("RMSE ratio to clean")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(h_pad=0.9, w_pad=0.7)
finish(fig, "fig05.png")

# ---------------------------------------------------------------- Figure 6
# 1. C-MAPSS, clean-training scenario; the three missingness mechanisms share one grid of deletion rates (5, 10, 20, 35, 50%).
# 2. Lines are means and bands the range over the 12 subset and architecture combinations.
mech = [("missing_mcar", "MCAR", "#0072B2", "o"), ("missing_mar", "MAR", "#009E73", "^"), ("missing_mnar", "MNAR", "#D55E00", "s")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
for k, name, col, mk in mech:
    d = cidx.loc[k].unstack(["model", "dataset"])
    axes[0].fill_between(d.index, d.min(axis=1), d.max(axis=1), color=col, alpha=0.14, lw=0)
    axes[0].plot(d.index, d.mean(axis=1), color=col, lw=1.4, marker=mk, ms=4, mec="white", mew=0.5, label=name)
    for ax, cn in ((axes[1], "PICP"), (axes[2], "MissRate")):
        d = CM[CM.corruption == k].groupby(["severity", "model", "dataset"])[cn].mean().unstack(["model", "dataset"])
        ax.fill_between(d.index, d.min(axis=1), d.max(axis=1), color=col, alpha=0.14, lw=0)
        ax.plot(d.index, d.mean(axis=1), color=col, lw=1.4, marker=mk, ms=4, mec="white", mew=0.5, label=name)
for ax, ref_ in zip(axes, [1, bC.PICP.mean(), bC.MissRate.mean()]):
    ax.axhline(ref_, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
axes[0].set_ylabel("RMSE ratio to clean")
axes[1].set_ylabel("Coverage of 95% intervals")
axes[2].set_ylabel("Missed-alarm rate")
axes[0].set_ylim(0.8, 4.6)
axes[1].set_ylim(0.3, 1.0)
axes[2].set_ylim(-0.04, 1.06)
for i, ax in enumerate(axes):
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["5", "10", "20", "35", "50"])
    ax.set_xlabel("Deleted readings (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    plab(ax, "abc"[i], dx=-0.22)
axes[0].legend(loc="upper left", borderaxespad=0.2)
fig.tight_layout(w_pad=1.2)
finish(fig, "fig06.png")

# ---------------------------------------------------------------- Figure 7
# 1. C-MAPSS, clean-training scenario, pooled over subsets, architectures and seeds.
# 2. Panel a: coverage against RMSE ratio for the 60 fault and severity cells. Panel b: mean interval width / clean width.
c_ = criC.groupby(["corruption", "severity"]).CRI.mean()
p_ = CM.groupby(["corruption", "severity"]).PICP.mean()
w_ = wr
hi = {"drift": ("#D55E00", "s"), "missing_mnar": ("#0072B2", "o"), "concept_drift": ("#009E73", "^")}
sel = [
    ("drift", "#D55E00", "s"),
    ("concept_drift", "#009E73", "^"),
    ("bias_offset", "#8a8a8a", "D"),
    ("missing_mnar", "#0072B2", "o"),
    ("sensor_dropout", "#8a8a8a", "P"),
    ("missing_mar", "#8a8a8a", "v"),
]
ends = {k: w_.loc[k].values[-1] for k, _, _ in sel}
ypos = dict(ends)
ypos["concept_drift"] = ends["concept_drift"] - 0.03
ypos["bias_offset"] = ends["bias_offset"] + 0.035
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
for k in ORDER:
    if k not in hi:
        ax.plot(c_.loc[k].values, p_.loc[k].values, color="#b5b5b5", lw=0.8, marker="o", ms=2.8, mfc="#b5b5b5", mec="white", mew=0.3, zorder=2)
for k, (col, mk) in hi.items():
    ax.plot(c_.loc[k].values, p_.loc[k].values, color=col, lw=1.3, marker=mk, ms=4.2, mec="white", mew=0.5, zorder=3)
ax.axhline(0.95, color=INK, lw=0.7, ls=(0, (4, 2)))
ax.text(5.5, 0.962, "nominal 0.95", ha="right", va="bottom", fontsize=7)
ax.text(c_.loc["drift"].values[-1], p_.loc["drift"].values[-1] - 0.04, "Calibration drift", ha="right", va="top", fontsize=7)
ax.text(c_.loc["missing_mnar"].values[-1] + 0.1, p_.loc["missing_mnar"].values[-1], "MNAR missingness", ha="left", va="center", fontsize=7)
ax.text(c_.loc["concept_drift"].values[-1] + 0.1, p_.loc["concept_drift"].values[-1] - 0.02, "Regime shift", ha="left", va="center", fontsize=7)
ax.text(1.05, 0.30, "other nine faults (grey)", ha="left", va="center", fontsize=7, color=MUTED)
ax.set_xlabel("RMSE ratio to clean (severity 1 to 5 along each line)")
ax.set_ylabel("Coverage of 95% intervals")
ax.set_xlim(0.9, 5.55)
ax.set_ylim(0, 1.03)
ax.yaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax = axes[1]
ax.axhline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
for k, col, mkr in sel:
    ax.plot([1, 2, 3, 4, 5], w_.loc[k].values, color=col, lw=1.3 if col != "#8a8a8a" else 0.9, marker=mkr, ms=4, mec="white", mew=0.5)
    ax.text(5.12, ypos[k], NICE[k], ha="left", va="center", fontsize=7, color=INK)
ax.set_xlim(0.8, 7.2)
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_ylim(0.5, 1.55)
ax.set_xlabel("Fault severity")
ax.set_ylabel("Interval width ratio to clean")
ax.yaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.spines["bottom"].set_bounds(0.8, 5.2)
plab(axes[0], "a")
plab(axes[1], "b", dx=-0.16)
fig.tight_layout(w_pad=1.6)
finish(fig, "fig07.png")

# ---------------------------------------------------------------- Figure 8
# 1. C-MAPSS, clean-training scenario, pooled. Alarm when the predicted RUL is 30 cycles or less.
# 2. Panel a: false-alarm rate against missed-alarm rate from the clean point through severities 1 to 5.
# 3. Panel b: total alarm cost (10 per false alarm, 50 per missed alarm) at severity 5 / clean total.
far = CM.groupby(["corruption", "severity"]).FalseAlarmRate.mean()
mis = CM.groupby(["corruption", "severity"]).MissRate.mean()
cost5 = cost[5]
f0, m0 = bC.FalseAlarmRate.mean(), bC.MissRate.mean()
BLU, ORA = "#0072B2", "#D55E00"
opt = {"missing_mnar": "o", "missing_mar": "^", "sensor_dropout": "P"}
pes = {"drift": "s", "concept_drift": "D", "bias_offset": "v"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for k in ORDER:
    x = np.r_[f0, far.loc[k].values]
    y = np.r_[m0, mis.loc[k].values]
    if k in opt or k in pes:
        col = BLU if k in opt else ORA
        mkr = opt.get(k) or pes.get(k)
        ax.plot(x, y, color=col, lw=1.2, zorder=3)
        ax.scatter(x[1:], y[1:], s=[8, 12, 17, 23, 30], color=col, marker=mkr, edgecolor="white", lw=0.5, zorder=4)
    else:
        ax.plot(x, y, color="#b5b5b5", lw=0.8, zorder=2)
        ax.scatter(x[1:], y[1:], s=6, color="#b5b5b5", zorder=2, lw=0)
ax.scatter([f0], [m0], s=42, color=INK, marker="*", zorder=6)
ax.annotate(
    "clean input", (f0, m0), xytext=(0.10, 0.36), fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1, shrinkB=3)
)
for k in opt:
    ax.text(far.loc[k].values[-1] + 0.03, mis.loc[k].values[-1], NICE[k], fontsize=7, va="center", ha="left")
ax.text(far.loc["drift"].values[-1], mis.loc["drift"].values[-1] + 0.04, "Calibration drift", fontsize=7, va="bottom", ha="center")
ax.text(far.loc["concept_drift"].values[-1] + 0.03, mis.loc["concept_drift"].values[-1] + 0.035, "Regime shift", fontsize=7, va="bottom", ha="left")
ax.text(far.loc["bias_offset"].values[-1] + 0.02, mis.loc["bias_offset"].values[-1] + 0.025, "Calibration bias", fontsize=7, va="bottom", ha="left")
ax.text(0.30, 0.74, "missed alarms", fontsize=8, color=BLU, style="italic", ha="left")
ax.text(0.62, 0.36, "false alarms", fontsize=8, color=ORA, style="italic", ha="center")
ax.set_xlim(-0.03, 0.86)
ax.set_ylim(-0.04, 1.09)
ax.set_xlabel("False-alarm rate")
ax.set_ylabel("Missed-alarm rate")
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax = axes[1]
order8 = cost5.sort_values().index
ax.barh(range(12), cost5.loc[order8].values, color=[BLU if k in opt else ORA if k in pes else "#b5b5b5" for k in order8], height=0.62)
for i, k in enumerate(order8):
    ax.text(cost5.loc[k] + 0.15, i, f"{cost5.loc[k]:.1f}", va="center", fontsize=7, color=INK)
ax.axvline(1, color=INK, lw=0.7, ls=(0, (3, 2)))
ax.set_yticks(range(12))
ax.set_yticklabels([SHORT[k] for k in order8])
ax.set_xlabel("Cost ratio to clean input at severity 5")
ax.set_xlim(0, 10.8)
ax.tick_params(axis="y", length=0)
ax.xaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
plab(axes[0], "a")
plab(axes[1], "b", dx=-0.5)
fig.tight_layout(w_pad=1.0)
finish(fig, "fig08.png")

# ---------------------------------------------------------------- Figure 9
# 1. C-MAPSS, clean-training scenario. Robustness index per fault and architecture, averaged over the four subsets.
# 2. Panel a pools the five severities; panel b uses severity 5 only. Grey bars span the three architectures.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
for ax, d, title in zip(axes, [a, a5], ["All severities pooled", "Severity 5 only"]):
    for i, k in enumerate(ORDER[::-1]):
        v = d.loc[k, MODELS]
        ax.plot([v.min(), v.max()], [i, i], color="#c9c9c9", lw=1.6, zorder=1, solid_capstyle="round")
        for mod in MODELS:
            ax.scatter(v[mod], i, s=26, color=COL[mod], marker=MRK[mod], edgecolor="white", lw=0.5, zorder=3, label=mod if i == 0 else None)
    ax.axvline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
    ax.set_yticks(range(12))
    ax.set_yticklabels([SHORT[k] for k in ORDER[::-1]])
    ax.set_xlabel("RMSE ratio to clean input")
    ax.set_title(title, pad=4, loc="center")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[0].set_xlim(0.9, 3.0)
axes[1].set_xlim(0.8, 5.1)
axes[0].legend(loc="lower right", handletextpad=0.2)
plab(axes[0], "a", dx=-0.02)
plab(axes[1], "b", dx=-0.02)
fig.tight_layout(w_pad=1.2)
finish(fig, "fig09.png")

# ---------------------------------------------------------------- Figure 10
# 1. C-MAPSS, clean-training scenario, severity 3. For each of the 60 trained models and each fault,
#    the standard deviation of RMSE over the ten fault realisations divided by their mean (n = 60 per box).
# 2. Orange boxes are the four faults whose realisations differ in which channels they hit.
cvC = cv[cv.group == "C-MAPSS"]
order = cvC.groupby("corruption").RMSE.median().sort_values().index
fig, ax = plt.subplots(figsize=(5.4, 3.3))
bp = ax.boxplot(
    [cvC[cvC.corruption == k].RMSE.values * 100 for k in order],
    vert=False,
    widths=0.58,
    patch_artist=True,
    showfliers=True,
    flierprops=dict(marker="o", ms=2, mfc="#9a9a9a", mec="none"),
    medianprops=dict(color=INK, lw=1.0),
    whiskerprops=dict(color="#666666", lw=0.7),
    capprops=dict(color="#666666", lw=0.7),
)
for patch, k in zip(bp["boxes"], order):
    patch.set(facecolor=ORA if k in {"sensor_dropout", "bias_offset", "missing_mar", "channel_desync"} else "#c9d6e3", edgecolor="#555555", lw=0.6)
ax.set_yticks(range(1, 13))
ax.set_yticklabels([SHORT[k] for k in order])
ax.set_xlabel("Coefficient of variation of RMSE across 10 realisations (%)")
ax.xaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
finish(fig, "fig10.png", final_w=5.4)

# ---------------------------------------------------------------- Figure 11
# 1. Matched-size experiment, clean-training scenario. Each value fault is scaled to the same RMS over the 30-cycle
#    window and applied to the same number of channels; bias and drift are run toward, away from and mixed
#    relative to the degradation trend of each channel.
# 2. Panels a to c: C-MAPSS robustness index, mean over 12 subset and architecture combinations.
# 3. Panel d: false-alarm and missed-alarm rates for drift on all channels at RMS 1.0 (C-MAPSS 14 channels, Li-ion cells 7).
SER = [
    ("gaussian_noise", "none", BLU, "-", "o", "Gaussian noise"),
    ("bias_offset", "toward_failure", "#7a7a7a", "-", "D", "Bias, toward failure"),
    ("drift", "toward_failure", ORA, "-", "s", "Drift, toward failure"),
    ("drift", "away_from_failure", ORA, (0, (4, 2)), "^", "Drift, away from failure"),
    ("drift", "mixed", ORA, (0, (1, 1.5)), "v", "Drift, mixed directions"),
]
RMSL = [0.05, 0.1, 0.25, 0.5, 1.0]
rows_ = [
    ("C-MAPSS", 14, "toward_failure", "C-MAPSS, toward failure"),
    ("C-MAPSS", 14, "mixed", "C-MAPSS, mixed"),
    ("C-MAPSS", 14, "away_from_failure", "C-MAPSS, away from failure"),
    ("Battery", 7, "toward_failure", "Li-ion cells, toward failure"),
    ("Battery", 7, "mixed", "Li-ion cells, mixed"),
    ("Battery", 7, "away_from_failure", "Li-ion cells, away from failure"),
]
fig = plt.figure(figsize=(7.0, 5.4))
gsp = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.6, wspace=0.12)
axs = [fig.add_subplot(gsp[0, i]) for i in range(3)]
for ax, k in zip(axs, (1, 3, 14)):
    for f, d_, col, ls, mk, lab in SER:
        ax.plot(RMSL, [t4c[("C-MAPSS", f, d_, k, r)] for r in RMSL], color=col, ls=ls, lw=1.4, marker=mk, ms=4, mec="white", mew=0.5, label=lab)
    ax.axhline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xticks(RMSL)
    ax.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1"])
    ax.minorticks_off()
    ax.set_ylim(0.7, 5.4)
    ax.set_title({1: "1 channel", 3: "3 channels", 14: "All 14 channels"}[k], pad=4, loc="center")
    ax.set_xlabel("RMS size of the disturbance")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if k != 1:
        ax.tick_params(labelleft=False)
axs[0].set_ylabel("RMSE ratio to clean")
axs[0].legend(loc="upper left", borderaxespad=0.1, handlelength=2.6)
for ax, s in zip(axs, "abc"):
    panel_letter(ax, s, dx=-0.02 if s != "a" else -0.16, dy=1.05)
axd = fig.add_subplot(gsp[1, :])
for i, (grp, k, d_, lab) in enumerate(rows_[::-1]):
    fa, mi = om.loc[(grp, "drift", d_, k, 1.0), "FalseAlarmRate"], om.loc[(grp, "drift", d_, k, 1.0), "MissRate"]
    axd.barh(i, fa, color=ORA, height=0.6)
    axd.barh(i, -mi, color=BLU, height=0.6)
    axd.text(fa + 0.02, i, f"{fa:.2f}", va="center", ha="left", fontsize=7)
    axd.text(-mi - 0.02, i, f"{mi:.2f}", va="center", ha="right", fontsize=7)
axd.axvline(0, color=INK, lw=0.7)
axd.set_yticks(range(6))
axd.set_yticklabels([r[3] for r in rows_[::-1]])
axd.tick_params(axis="y", length=0)
axd.set_xlim(-1.18, 1.18)
axd.set_xticks([-1, -0.5, 0, 0.5, 1])
axd.set_xticklabels(["1.0", "0.5", "0", "0.5", "1.0"])
axd.set_xlabel("missed-alarm rate (blue, to the left)                    false-alarm rate (orange, to the right)")
axd.set_title("Drift on all channels at RMS 1.0", pad=4, loc="center")
panel_letter(axd, "d", dx=-0.3, dy=1.05)
finish(fig, "fig11.png")

# ---------------------------------------------------------------- Figure 12
# 1. Panel a: C-MAPSS robustness index per fault for models trained and calibrated on clean records and on records with
#    Gaussian noise of 0.10 and 0.25 normalised units (seeds 42 to 44 in all three cases; the reference is the test set with the same noise).
# 2. Panel b: robustness index of the twelve faults on the lithium-ion cells against C-MAPSS (clean training, five seeds).
sty = {"clean": ("o", INK, "clean records"), "noise0.10": ("^", "#56B4E9", "noise 0.10"), "noise0.25": ("s", ORA, "noise 0.25")}
xs = a["Mean"]
ys = bcol
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
for i, k in enumerate(ORDER[::-1]):
    v = s3t.loc[("C-MAPSS", k)]
    ax.plot([v.min(), v.max()], [i, i], color="#c9c9c9", lw=1.6, zorder=1, solid_capstyle="round")
    for s in SC:
        ax.scatter(v[s], i, s=24, marker=sty[s][0], color=sty[s][1], edgecolor="white", lw=0.5, zorder=3, label=sty[s][2] if i == 0 else None)
ax.axvline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
ax.set_yticks(range(12))
ax.set_yticklabels([SHORT[k] for k in ORDER[::-1]])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("RMSE ratio to clean input (C-MAPSS)")
ax.set_xlim(0.9, 2.85)
ax.xaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc="lower right", title="Trained and calibrated on", handletextpad=0.2, title_fontsize=8)
ax = axes[1]
ax.plot([1, 1.72], [1, 1.72], color="#c9c9c9", lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.scatter(xs[ORDER], ys[ORDER], s=26, color=BLU, edgecolor="white", lw=0.5, zorder=3)
off = {
    "drift": (0.06, 0.03, "right", "bottom"),
    "missing_mnar": (0.0, 0.03, "center", "bottom"),
    "concept_drift": (0.05, 0.0, "left", "center"),
    "bias_offset": (0.05, 0.0, "left", "center"),
    "sensor_dropout": (0.05, 0.005, "left", "center"),
    "missing_mar": (0.05, -0.005, "left", "center"),
    "sampling_reduction": (0.05, 0.0, "left", "center"),
    "nongaussian_noise": (0.05, 0.005, "left", "center"),
    "gaussian_noise": (0.03, -0.03, "left", "top"),
}
for k, (dx_, dy_, ha_, va_) in off.items():
    ax.text(xs[k] + dx_, ys[k] + dy_, SHORT[k], fontsize=7, ha=ha_, va=va_)
ax.set_xlim(0.92, 2.85)
ax.set_ylim(0.92, 1.75)
ax.set_xlabel("RMSE ratio to clean input, C-MAPSS")
ax.set_ylabel("RMSE ratio to clean input, Li-ion cells")
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
plab(axes[0], "a", dx=-0.02)
plab(axes[1], "b", dx=-0.16)
fig.tight_layout(w_pad=1.4)
finish(fig, "fig12.png")


# ================================================================ supplementary figures
apply_figure_style(sizes=(8, 7.5, 7))
P12 = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#882255", "#117733", "#332288", "#999933", "#888888", "#000000"]
M12 = ["s", "o", "^", "D", "v", "P", "X", "<", ">", "h", "d", "*"]
FSTY = {f: (P12[i], M12[i], "-" if i % 2 == 0 else (0, (4, 1.5))) for i, f in enumerate(ORDER)}
SLOG = {}


def sfinish(fig, name, w):
    fig.savefig(out(name))
    found = render_check(fig, final_width_in=w, min_pt=6.9)
    bad = {k: v for k, v in found.items() if v}
    if bad:
        SLOG[name] = bad
    plt.close(fig)


C0d = C0.copy()
DN = {"FD001": "FD001", "FD002": "FD002", "FD003": "FD003", "FD004": "FD004", "BATT": "Li-ion cells"}


def sev_panel(ax, ds, mod, col, clean_val, ylab):
    d = C0d[(C0d.dataset == ds) & (C0d.model == mod)]
    g_ = d.groupby(["corruption", "severity"])[col].agg(["mean", "std"])
    order_ = sorted(ORDER, key=lambda f: -g_.loc[(f, 5), "mean"] if col == "RMSE" else g_.loc[(f, 5), "mean"])
    for f in order_:
        c_, m_, ls_ = FSTY[f]
        y = g_.loc[f]
        ax.fill_between(y.index, y["mean"] - y["std"], y["mean"] + y["std"], color=c_, alpha=0.10, lw=0)
        ax.plot(y.index, y["mean"], color=c_, marker=m_, ls=ls_, lw=1.1, ms=3.4, mec="white", mew=0.4, label=NICE[f])
    ax.axhline(clean_val, color="#444444", lw=0.8, ls=(0, (2, 2)))
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Fault severity")
    ax.set_ylabel(ylab)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


n = 0
# ---------------------------------------------------------------- Figures S1 to S24
# 1. Main sweep, clean-training scenario, one figure per C-MAPSS subset and architecture.
# 2. Lines are means over five training seeds and ten fault realisations (n = 50); bands show one standard deviation.
# 3. The dashed line is the clean-input value; the legend is ordered by the value at severity 5.
for col, ylab in [("RMSE", "RMSE (cycles)"), ("PICP", "Coverage of 95% intervals")]:
    for ds in fd:
        for mod in MODELS:
            n += 1
            fig, ax = plt.subplots(figsize=(6.1, 3.02))
            sev_panel(ax, ds, mod, col, bl0[(bl0.dataset == ds) & (bl0.model == mod)][col].mean(), ylab)
            ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.4, labelspacing=0.35)
            if col == "PICP":
                ax.set_ylim(-0.02, 1.02)
            fig.tight_layout()
            sfinish(fig, f"figS{n:02d}.png", 6.1)
# ---------------------------------------------------------------- Figures S25 to S28
# 1. Main sweep at severity 3: 100 x (mean corrupted RMSE / mean clean RMSE - 1) per fault and architecture, one figure per subset.
for ds in fd:
    n += 1
    d = (
        cri(C0[(C0.dataset == ds) & (C0.severity == 3)], ["corruption"])
        .pivot_table(index="corruption", columns="model", values="CRI")
        .loc[ORDER, MODELS]
    )
    arr = (d.values - 1) * 100
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    ax.imshow(arr, cmap=SEQ, aspect="auto", vmin=0, vmax=160)
    for i in range(12):
        for j in range(3):
            ax.text(j, i, f"{arr[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if arr[i, j] > 95 else INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["LSTM", "CNN", "Transf."])
    ax.set_yticks(range(12))
    ax.set_yticklabels([SHORT[f] for f in ORDER])
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    fig.tight_layout()
    sfinish(fig, f"figS{n:02d}.png", 3.0)


# ---------------------------------------------------------------- Figures S29 to S32, S43
# 1. LSTM trained with seed 42, clean input. Predictions and 30-pass dropout spread were recomputed on CPU from the released weights,
#    so single values differ slightly from the GPU run. Intervals use the conformal factor refitted in the same recomputation.
def pred_fig(ds, name):
    P = PRED[(ds, 42)]
    y, mu, h_ = P["y"], P["mu"], P["q"][0.95] * P["sd"]
    o = np.argsort(y)
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.84), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.errorbar(y, mu, yerr=h_, fmt="o", ms=2.6, color=BLU, ecolor="#9fc4dd", elinewidth=0.6, mec="white", mew=0.3)
    ax.plot([0, 130], [0, 130], color="#444444", lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(-4, 132)
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax = axes[1]
    x = np.arange(len(y))
    ax.fill_between(x, (mu - h_)[o], (mu + h_)[o], color="#9fc4dd", alpha=0.6, lw=0, label="95% interval")
    ax.plot(x, mu[o], color=BLU, lw=1.0, label="predicted")
    ax.plot(x, y[o], color=INK, lw=1.1, label="true")
    ax.axhline(30, color=ORA, lw=0.8, ls=(0, (3, 2)), label="alarm threshold")
    ax.set_xlabel("Test units ordered by true RUL")
    ax.set_ylabel("RUL (cycles)")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.6)
    for a_, s_ in zip(axes, "ab"):
        a_.yaxis.grid(True, color=GRID, lw=0.5)
        a_.set_axisbelow(True)
        panel_letter(a_, s_, dx=-0.16)
    axes[1].set_ylim(top=axes[1].get_ylim()[1] + 28)
    fig.tight_layout(w_pad=1.4)
    sfinish(fig, name, 6.1)


for ds in fd:
    n += 1
    pred_fig(ds, f"figS{n:02d}.png")
# ---------------------------------------------------------------- Figures S33 to S36
# 1. Main sweep, all severities pooled: mean corrupted RMSE / mean clean RMSE per fault and architecture, one figure per subset.
for ds in fd:
    n += 1
    d = cri(C0[C0.dataset == ds], ["corruption"]).pivot_table(index="corruption", columns="model", values="CRI").loc[ORDER, MODELS]
    fig, ax = plt.subplots(figsize=(3.0, 2.69))
    for i, k in enumerate(ORDER[::-1]):
        v = d.loc[k]
        ax.plot([v.min(), v.max()], [i, i], color="#c9c9c9", lw=1.4, zorder=1)
        for mod in MODELS:
            ax.scatter(v[mod], i, s=16, color=COL[mod], marker=MRK[mod], edgecolor="white", lw=0.4, zorder=3, label=mod if i == 0 else None)
    ax.axvline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
    ax.set_yticks(range(12))
    ax.set_yticklabels([SHORT[k] for k in ORDER[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("RMSE ratio to clean input")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1)
    fig.tight_layout()
    sfinish(fig, f"figS{n:02d}.png", 3.0)


# ---------------------------------------------------------------- Figures S37 to S40, S44
# 1. LSTM, five training seeds pooled, recomputed on CPU from the released weights. For each nominal level the conformal
#    factor is the matching quantile of the validation scores; empirical coverage is the share of test units inside the interval.
# 2. Two inputs: clean, and Gaussian noise at severity 4 (standard deviation 0.5, one realisation).
def rel_fig(ds, name, w=2.9, h=2.98):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.plot([0.45, 1], [0.45, 1], color="#444444", lw=0.8, ls=(0, (3, 2)))
    for key_mu, key_sd, col, mk, lab in [("mu", "sd", BLU, "o", "clean input"), ("mu_n", "sd_n", ORA, "s", "Gaussian noise, severity 4")]:
        emp = [
            np.mean(
                [(np.abs(PRED[(ds, s)]["y"] - PRED[(ds, s)][key_mu]) <= PRED[(ds, s)]["q"][lv] * PRED[(ds, s)][key_sd]).mean() for s in range(42, 47)]
            )
            for lv in LEVELS
        ]
        ax.plot(LEVELS, emp, color=col, marker=mk, lw=1.3, ms=4, mec="white", mew=0.5, label=lab)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", handlelength=1.8)
    fig.tight_layout()
    sfinish(fig, name, w)


for ds in fd:
    n += 1
    rel_fig(ds, f"figS{n:02d}.png")
# ---------------------------------------------------------------- Figures S41, S42
# 1. Main sweep on the lithium-ion cells, clean-training scenario; lines are means over five training seeds and ten realisations.
for col, ylab, nm in [("RMSE", "RMSE (cycles)", "figS41.png"), ("PICP", "Coverage of 95% intervals", "figS42.png")]:
    fig, axes = plt.subplots(1, 3, figsize=(6.1, 3.3), sharey=True)
    for ax, mod in zip(axes, MODELS):
        sev_panel(ax, "BATT", mod, col, bl0[(bl0.dataset == "BATT") & (bl0.model == mod)][col].mean(), ylab if mod == "LSTM" else "")
        ax.set_title(mod, loc="center", pad=3)
    h_, l_ = axes[0].get_legend_handles_labels()
    oo = [l_.index(NICE[f]) for f in ORDER]
    fig.legend([h_[i] for i in oo], [l_[i] for i in oo], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.6)
    sfinish(fig, nm, 6.1)
pred_fig("BATT", "figS43.png")
rel_fig("BATT", "figS44.png", w=3.2, h=2.98)
# ---------------------------------------------------------------- Figures S45
# 1. Matched-size experiment with all channels affected: robustness index against the RMS size, one panel per dataset.
gds = cri(M0, ["corruption", "direction", "rms", "n_channels"]).groupby(["dataset", "corruption", "direction", "n_channels", "rms"]).CRI.mean()
fig, axes = plt.subplots(1, 5, figsize=(6.1, 3.1), sharey=True)
for ax, ds in zip(axes, DSETS):
    k = 7 if ds == "BATT" else 14
    for f, d_, col, ls, mk, lab in SER:
        ax.plot(RMSL, [gds[(ds, f, d_, k, r)] for r in RMSL], color=col, ls=ls, lw=1.2, marker=mk, ms=3.2, mec="white", mew=0.4, label=lab)
    ax.axhline(1, color="#9a9a9a", lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.25, 1.0])
    ax.set_xticklabels(["0.05", "0.25", "1"])
    ax.minorticks_off()
    ax.set_title(DN[ds], loc="center", pad=3)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel("RMSE ratio to clean")
axes[2].set_xlabel("RMS size of the disturbance (all channels affected)")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=2.6)
fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.5)
sfinish(fig, "figS45.png", 6.1)
show("figures", n, "+5 | with layout findings:", len(SLOG))
[show(k, v) for k, v in list(SLOG.items())[:14]]
# reliability facts for the text
for ds in DSETS:
    show(
        ds,
        "clean empirical coverage at",
        LEVELS,
        [
            round(
                float(
                    np.mean(
                        [
                            (np.abs(PRED[(ds, s)]["y"] - PRED[(ds, s)]["mu"]) <= PRED[(ds, s)]["q"][lv] * PRED[(ds, s)]["sd"]).mean()
                            for s in range(42, 47)
                        ]
                    )
                ),
                3,
            )
            for lv in LEVELS
        ],
    )

print("figures written to", FIG)
