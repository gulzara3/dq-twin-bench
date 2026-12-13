"""Figure 1: structure of DQ-Twin-Bench and of the knowledge layer.

The diagram is a schematic of the study design. The counts of trained models and
of corrupted evaluations are read from the result files; the small traces in the
fault injector are synthetic illustrations.

Usage:
    python analysis/make_fig01_framework.py      # writes figures/fig01.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply_figure_style

ROOT = Path(__file__).resolve().parents[1]
baseline = pd.read_csv(ROOT / "results" / "baseline.csv")
scenario = pd.read_csv(ROOT / "results" / "sweep_main.csv", usecols=["scenario"]).scenario
n_models = len(baseline)
n_main, n_noisy = int((scenario == "clean").sum()), int((scenario != "clean").sum())
n_match = len(pd.read_csv(ROOT / "results" / "sweep_matched.csv", usecols=[0]))
n_total = n_main + n_match + n_noisy

W, H = 6.2, 7.04
C = dict(P=("#0072B2", "#E7F1F8"), D=("#B34E00", "#FCEEE3"), V=("#00795A", "#E4F4EE"), E=("#6A4C93", "#EFEAF5"), K=("#8A6100", "#FAF2DC"))
INK, BODY, GREY, ORANGE = "#111111", "#333333", "#4D4D4D", "#B34E00"
DASH = (0, (3.5, 2.2))


def Y(y):
    """The layout is written top-down, in inches."""
    return H - y


def box(ax, x, y, w, h, edge, lw=1.0, fc="white", r=0.06, z=3):
    ax.add_patch(
        FancyBboxPatch((x, Y(y + h)), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, facecolor=fc, edgecolor=edge, linewidth=lw, zorder=z)
    )


def band(ax, y, h, name, key):
    dark, tint = C[key]
    box(ax, 0.04, y, 5.90, h, tint, lw=0, fc=tint, r=0.08, z=1)
    box(ax, 0.04, y, 0.25, h, dark, lw=0, fc=dark, r=0.08, z=2)
    ax.text(0.165, Y(y + h / 2), name, rotation=90, ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=4)


def badge(ax, x, y, label, key):
    ax.add_patch(Circle((x, Y(y)), 0.092, facecolor=C[key][0], edgecolor="white", linewidth=0.8, zorder=6))
    ax.text(x, Y(y) - 0.004, label, ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=7)


def card(ax, x, y, w, h, title, lines, key, num=None, dy=0.112):
    box(ax, x, y, w, h, C[key][0])
    top = y + (h - (0.13 + len(lines) * dy)) / 2
    ax.text(x + w / 2, Y(top + 0.065), title, ha="center", va="center", color=INK, fontsize=8, fontweight="bold", zorder=5)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, Y(top + 0.13 + dy * (i + 0.5) + 0.01), s, ha="center", va="center", color=BODY, fontsize=7, zorder=5)
    if num is not None:
        badge(ax, x + 0.02, y + 0.02, str(num), key)


def route(ax, pts, color=GREY, ls="-", lw=1.1, head=True, z=4):
    pts = [(x, Y(y)) for x, y in pts]
    if len(pts) > 2 or not head:
        xs, ys = zip(*(pts[:-1] if head else pts))
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)
    if head:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5, color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z
            )
        )


def note(ax, x, y, s, color=BODY, bg=None, rot=0, ha="center", style="normal"):
    ax.text(
        x,
        Y(y),
        s,
        ha=ha,
        va="center",
        color=color,
        fontsize=7,
        rotation=rot,
        fontstyle=style,
        zorder=8,
        linespacing=1.15,
        bbox=None if bg is None else dict(facecolor=bg, edgecolor="none", pad=1.2),
    )


apply_figure_style(sizes=(8, 7.5, 7))
plt.rcParams["savefig.bbox"] = "standard"
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
c1, c2, c3, bw = 0.42, 2.30, 4.18, 1.66
m1, m2, m3 = c1 + bw / 2, c2 + bw / 2, c3 + bw / 2

# physical space
band(ax, 0.06, 1.30, "PHYSICAL SPACE", "P")
card(ax, c1, 0.30, bw, 0.44, "Turbofan fleet", ["C-MAPSS FD001 to FD004", "707 test engines"], "P", 1, dy=0.108)
card(ax, c1, 0.82, bw, 0.44, "Lithium-ion cells", ["43 cells cycled to end of life", "11 test cells"], "P", 2, dy=0.108)
card(
    ax,
    c2,
    0.43,
    bw,
    0.70,
    "Telemetry and QA gate",
    ["engines: 21 sensors, 3 settings", "cells: 7 channels per cycle", "checks: gaps, duplicates,", "constant channels"],
    "P",
    3,
)
card(ax, c3, 0.47, bw, 0.62, "Maintenance planner", ["receives the prognosis with", "its data-quality risk class", "and a recommended response"], "P")
route(ax, [(c1 + bw, 0.58), (c2, 0.58)])
route(ax, [(c1 + bw, 1.04), (c2, 1.04)])
route(ax, [(m3, 0.47), (m3, 0.185), (m1, 0.185), (m1, 0.30)], color=INK, ls=DASH, lw=1.0)
note(ax, m2, 0.185, "maintenance action", bg=C["P"][1], style="italic")

# data-quality layer
band(ax, 1.52, 2.06, "DATA-QUALITY LAYER", "D")
route(ax, [(m2, 1.13), (m2, 1.44), (m1, 1.44), (m1, 1.66)])
card(
    ax,
    c1,
    1.66,
    bw,
    0.72,
    "Preprocessing",
    ["14 or 7 channels per unit", "RUL cap 125 cycles", "regime-wise z-score", "window W = 30 cycles"],
    "D",
    4,
)
ix, iw = 2.62, 3.22
box(ax, ix, 1.66, iw, 1.10, C["D"][0])
badge(ax, ix + 0.02, 1.68, "5", "D")
ax.text(ix + iw / 2, Y(1.785), "Fault injector", ha="center", va="center", color=INK, fontsize=8, fontweight="bold", zorder=5)
ax.text(ix + iw / 2, Y(1.92), "12 fault types × 5 severities × 10 injection seeds", ha="center", va="center", color=BODY, fontsize=7, zorder=5)
route(ax, [(c1 + bw, 2.02), (ix, 2.02)], color=ORANGE)
note(ax, (c1 + bw + ix) / 2, 1.86, "test\nwindows", color=ORANGE)

t = np.linspace(0, 1, 60)
rng = np.random.default_rng(1)
clean = 0.18 + 0.45 * t**1.7 + 0.012 * np.sin(18 * t)  # synthetic rising signal


def faulty(name):
    """One illustrative fault of each family, applied to the synthetic signal."""
    if name == "Value":
        return clean + 0.34 * t + 0.02 * rng.standard_normal(t.size)
    if name == "Completeness":
        y = clean.copy()
        for a, b in [(14, 26), (38, 50)]:
            y[a:b] = y[a - 1]
        return y
    if name == "Timing":
        return np.repeat(clean[::10], 10)[: t.size]
    if name == "Availability":
        return np.where(t > 0.55, 0.02, clean)
    return np.where(t > 0.5, 1.45 * clean + 0.12, clean)


families = [("Value", "4 faults"), ("Completeness", "3 faults"), ("Timing", "3 faults"), ("Availability", "1 fault"), ("Context", "1 fault")]
pitch, gw, gh, gy = 0.63, 0.50, 0.34, 2.03
gx0 = ix + (iw - 5 * pitch) / 2
for k, (name, count) in enumerate(families):
    cx = gx0 + pitch * (k + 0.5)
    x0 = cx - gw / 2
    box(ax, x0, gy, gw, gh, "#C9C9C9", lw=0.6, fc="#FAFAFA", r=0.03, z=4)
    sx = x0 + 0.04 + (gw - 0.08) * t
    sy = lambda v: Y(gy + gh - 0.04) + (gh - 0.08) * np.clip(v, 0, 1.0)
    ax.plot(sx, sy(clean), color="#8C8C8C", linewidth=0.9, zorder=5, solid_capstyle="round")
    ax.plot(sx, sy(faulty(name)), color=ORANGE, linewidth=1.15, zorder=6, solid_capstyle="round")
    ax.text(cx, Y(2.475), name, ha="center", va="center", color=INK, fontsize=7, zorder=5)
    ax.text(cx, Y(2.59), count, ha="center", va="center", color=BODY, fontsize=7, zorder=5)

cw = (c3 + bw - c2 - 0.20) / 3
chips = [c2 + k * (cw + 0.10) for k in range(3)]
experiments = [
    ("A", "Main sweep", "test-time faults", n_main),
    ("B", "Matched size", "equal fault size", n_match),
    ("C", "Noisy records", "noisy training data", n_noisy),
]
for x, (letter, title, line, n) in zip(chips, experiments):
    box(ax, x, 2.92, cw, 0.48, C["D"][0], lw=0.9)
    badge(ax, x + 0.02, 2.94, letter, "D")
    ax.text(x + cw / 2, Y(3.02), title, ha="center", va="center", color=INK, fontsize=7.5, fontweight="bold", zorder=5)
    ax.text(x + cw / 2, Y(3.15), line, ha="center", va="center", color=BODY, fontsize=7, zorder=5)
    ax.text(x + cw / 2, Y(3.27), f"{n:,} evaluations", ha="center", va="center", color=BODY, fontsize=7, zorder=5)
mid = [x + cw / 2 for x in chips]
route(ax, [(ix + iw / 2, 2.76), (ix + iw / 2, 2.84)], color=ORANGE, head=False)
route(ax, [(mid[0], 2.84), (mid[2], 2.84)], color=ORANGE, head=False)
for x in mid:
    route(ax, [(x, 2.84), (x, 2.92)], color=ORANGE)
    route(ax, [(x, 3.40), (x, 3.49)], color=ORANGE, head=False)
x_in = c1 + 1.22
route(ax, [(mid[2], 3.49), (x_in, 3.49), (x_in, 3.94)], color=ORANGE)
note(ax, 3.80, 3.66, f"corrupted test windows, {n_total:,} evaluations in total", color=ORANGE)
x_train = c1 + 0.36
route(ax, [(x_train, 2.38), (x_train, 3.94)])
note(ax, x_train + 0.07, 2.90, "training and calibration\nwindows: clean (A, B)\nor noisy (C)", ha="left")

# virtual space
band(ax, 3.74, 0.88, "VIRTUAL SPACE", "V")
card(ax, c1, 3.94, bw, 0.52, "Surrogate models", ["LSTM, 1D-CNN, Transformer", f"5 training seeds, {n_models} models"], "V", 6)
card(ax, c2, 3.94, bw, 0.52, "Monte Carlo dropout", ["30 stochastic passes", "mean and standard deviation"], "V", 7)
card(ax, c3, 3.94, bw, 0.52, "Conformal calibration", ["split-conformal quantile from", "validation units, 95% interval"], "V", 8)
route(ax, [(c1 + bw, 4.20), (c2, 4.20)])
route(ax, [(c2 + bw, 4.20), (c3, 4.20)])

# evaluation layer
band(ax, 4.78, 0.88, "EVALUATION", "E")
route(ax, [(m3, 4.46), (m3, 4.70), (m1, 4.70)], head=False)
for x in (m1, m2, m3):
    route(ax, [(x, 4.70), (x, 4.98)])
card(ax, c1, 4.98, bw, 0.52, "Accuracy", ["RMSE, MAE, PHM08 score", "robustness index (CRI)"], "E", 9)
card(ax, c2, 4.98, bw, 0.52, "Uncertainty", ["interval coverage (PICP)", "interval width (MPIW)"], "E", 10)
card(ax, c3, 4.98, bw, 0.52, "Maintenance decision", ["alarm threshold 30 cycles", "false alarms, misses, cost"], "E", 11)

# knowledge layer
band(ax, 5.82, 0.94, "KNOWLEDGE", "K")
for x in (m2, m3):
    route(ax, [(x, 5.50), (x, 5.74)], head=False)
route(ax, [(m3, 5.74), (m1, 5.74)], head=False)
route(ax, [(m1, 5.50), (m1, 6.02)])
card(ax, c1, 6.02, bw, 0.60, "Decision-safe limits", ["coverage and alarm rates stay", "within 0.05 of clean input"], "K", 12)
card(ax, c2, 6.02, bw, 0.60, "Risk classes", ["I: no tolerable level", "II: limit at level 1 to 3", "III: limit at level 4 or 5"], "K", 13)
card(ax, c3, 6.02, bw, 0.60, "Knowledge base", ["one JSON entry per fault", "six decision rules"], "K", 14)
route(ax, [(c1 + bw, 6.32), (c2, 6.32)])
route(ax, [(c2 + bw, 6.32), (c3, 6.32)])
x_back = 6.07
route(ax, [(c3 + bw, 6.32), (x_back, 6.32), (x_back, 0.78), (c3 + bw, 0.78)], color=INK, ls=DASH, lw=1.0)
note(ax, x_back, 3.55, "decision support in service", bg="white", rot=90, style="italic")

# key
for x, colour, ls, label in [
    (0.50, GREY, "-", "clean data and results"),
    (2.35, ORANGE, "-", "corrupted test windows"),
    (4.20, INK, DASH, "intended use in service"),
]:
    ax.plot([x, x + 0.34], [Y(6.90), Y(6.90)], color=colour, linestyle=ls, linewidth=1.2)
    ax.text(x + 0.42, Y(6.90), label, ha="left", va="center", fontsize=7, color=BODY)

out = ROOT / "figures" / "fig01.png"
fig.savefig(out, dpi=600)
print("written", out.relative_to(ROOT))
