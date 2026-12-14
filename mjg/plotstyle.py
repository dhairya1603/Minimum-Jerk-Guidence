import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
PHASE_COLORS = {1: SERIES[0], 2: SERIES[1], 3: SERIES[2]}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 1.4,
    "legend.frameon": False, "legend.fontsize": 8,
})


def limit_line(ax, y, label):
    ax.axhline(y, color=INK2, lw=1, ls="--")
    ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=7, color=INK2)
