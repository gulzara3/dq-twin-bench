"""Matplotlib settings and two small helpers shared by the figure scripts."""

import matplotlib as mpl
import matplotlib.pyplot as plt

META_GREY = "#6B6B6B"


def apply_figure_style(sizes=(9, 8, 7), frame="open", grid=False):
    """Set the rcParams used for every figure of the paper.

    sizes: (base, secondary, tick) font sizes in points, for titles and axis
    labels, for legends and annotations, and for tick labels.
    """
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": base,
            "axes.labelsize": base,
            "axes.titlesize": base,
            "legend.fontsize": secondary,
            "xtick.labelsize": tick,
            "ytick.labelsize": tick,
            "axes.linewidth": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": boxed,
            "axes.spines.right": boxed,
            "axes.spines.left": frame != "none",
            "axes.spines.bottom": frame != "none",
            "axes.grid": bool(grid),
            "legend.frameon": False,
            "figure.dpi": 200,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.labelweight": "normal",
            "lines.linewidth": 1.5,
            "patch.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax, letter, dx=-0.18, dy=1.02, fontsize=None):
    """Bold lower-case panel letter outside the top-left corner of an axes."""
    if fontsize is None:
        fontsize = plt.rcParams["font.size"] + 1
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None):
    """Small cue in a corner of the axes that says which direction is better."""
    if fontsize is None:
        fontsize = plt.rcParams["legend.fontsize"]
    pos = {"upper left": (0.02, 0.98), "upper right": (0.98, 0.98), "lower left": (0.02, 0.02), "lower right": (0.98, 0.02)}[loc]
    down = text.strip().lower().startswith("lower")
    arrow = ("↓" if down else "↑") if axis == "y" else ("←" if down else "→")
    ax.text(
        pos[0],
        pos[1],
        arrow + " " + text,
        transform=ax.transAxes,
        fontsize=fontsize,
        color=META_GREY,
        ha="left" if "left" in loc else "right",
        va="top" if "upper" in loc else "bottom",
    )
