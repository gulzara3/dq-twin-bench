"""Figure 13: decision-safe severity map, drawn from the knowledge base.

Usage:
    python analysis/make_fig13_decision_map.py      # writes figures/fig13.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply_figure_style, panel_letter

ROOT = Path(__file__).resolve().parents[1]
KB = json.loads((ROOT / "knowledge_base" / "dq_twin_bench_knowledge_base.json").read_text(encoding="utf-8"))
FILL = {"ok": "#FFFFFF", "C": "#DCDCDC", "F": "#F6C9A8", "M": "#A9CDE6", "FM": "#D9C2E3"}
EDGE = "#8A8A8A"


def cell_kind(v):
    f, m = "false_alarms" in v, "missed_alarms" in v
    return "FM" if (f and m) else "F" if f else "M" if m else "C" if v else "ok"


def letters(v):
    return "+".join(t for t, k in [("C", "coverage"), ("F", "false_alarms"), ("M", "missed_alarms")] if k in v)


apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 2, figsize=(6.25, 3.75), sharey=True, gridspec_kw=dict(wspace=0.07, left=0.275, right=0.99, top=0.91, bottom=0.215))
for ax, key, title in [(axes[0], "cmapss_turbofan", "C-MAPSS engines"), (axes[1], "lithium_ion_cells", "Lithium-ion cells")]:
    for r, entry in enumerate(KB["faults"]):
        c = entry["consequences"][key]
        limit = c["decision_safe_limit"]["tolerance_0.05"]
        for s, v in enumerate(c["conditions_violated_by_level_tolerance_0.05"]):
            ax.add_patch(Rectangle((s + 0.5, r - 0.5), 1, 1, facecolor=FILL[cell_kind(v)], edgecolor=EDGE, linewidth=0.5))
            if v:
                ax.text(s + 1, r, letters(v), ha="center", va="center", fontsize=7, color="black")
        ax.plot([limit + 0.5, limit + 0.5], [r - 0.5, r + 0.5], color="black", linewidth=2.2, solid_capstyle="butt", zorder=5)
    ax.set_xlim(0.44, 5.56)
    ax.set_ylim(len(KB["faults"]) - 0.5, -0.5)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Severity level")
    ax.set_title("      " + title if ax is axes[1] else title, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
axes[0].set_yticks(range(len(KB["faults"])))
axes[0].set_yticklabels([e["name"] for e in KB["faults"]])
panel_letter(axes[0], "a", dx=-0.72, dy=1.03)
panel_letter(axes[1], "b", dx=0.0, dy=1.03)
handles = [
    Patch(facecolor=FILL["ok"], edgecolor=EDGE, label="within tolerance"),
    Patch(facecolor=FILL["C"], edgecolor=EDGE, label="C: coverage loss only"),
    Patch(facecolor=FILL["F"], edgecolor=EDGE, label="F: false alarms"),
    Patch(facecolor=FILL["M"], edgecolor=EDGE, label="M: missed alarms"),
    Patch(facecolor=FILL["FM"], edgecolor=EDGE, label="F and M together"),
    Line2D([0], [0], color="black", linewidth=2.2, label="decision-safe limit"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, handlelength=1.3, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
out = ROOT / "figures" / "fig13.png"
fig.savefig(out, dpi=400)
print("written", out.relative_to(ROOT))
