"""Bell preparation. The map shows discrete cells and a linear zero contour."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from comb import bell

grid = np.arange(6, 21, 2)
losses = [1.0, 0.99, 0.95]
colors = {6: "#D55E00", 10: "#009E73", 14: "#0072B2", 20: "#7A4BA0"}


def series(a, t):
    p = "reduced" if a else "reference"
    return np.array([bell(p, a, s, t, "X") for s in grid])


gains = np.array([[series(a, t) - series(None, t) for a in grid] for t in losses])
limit = np.abs(gains).max()
assert gains.shape == (3, 8, 8) and abs(limit - 11.159243) < 1e-6
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.7, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 3, sharex="col", figsize=(9.4, 5.0))
fig.subplots_adjust(
    left=0.077, right=0.910, bottom=0.177, top=0.935, hspace=0.215, wspace=0.23
)
for j, t in enumerate(losses):
    ax = axes[0, j]
    for a, c in colors.items():
        ax.plot(
            grid,
            series(a, t),
            "-o",
            color=c,
            lw=1.35,
            ms=3.5,
            label=rf"Reduced: $s_A={a}$ dB",
        )
    ax.plot(grid, series(None, t), "k--", lw=1.3, label="Reference: four measurements")
    ax.grid(alpha=0.22)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_title(
        f"({chr(97 + j)}) {round(100 * (1 - t))}% output loss", loc="left", fontsize=10
    )
    if j == 0:
        ax.set_ylabel(r"$X_1 X_2$ effective squeezing (dB)")
    ax = axes[1, j]
    im = ax.imshow(
        gains[j],
        extent=[5, 21, 5, 21],
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.contour(grid, grid, gains[j], levels=[0], colors="black", linewidths=1)
    ax.set_title(f"({chr(100 + j)}) Reduced − reference", loc="left", fontsize=10)
    if j == 0:
        ax.set_ylabel(r"Gaussian input $s_A$ (dB)")
    ax.set_xticks(grid)
    ax.set_xlim(5, 21)
    ax.set_yticks([6, 10, 14, 18, 20])
# Keep the centers of the gain cells vertically aligned with the curve samples.
fig.supxlabel(r"Sensor squeezing $s_S$ (dB)", x=0.4935, y=0.084, fontsize=10)
box = axes[1, -1].get_position()
cax = fig.add_axes([box.x1 + 0.012, box.y0, 0.011, box.height])
fig.colorbar(im, cax=cax, label="Gain (dB)")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.50, 0.001),
    ncol=5,
    fontsize=8.5,
    frameon=False,
    columnspacing=1.1,
)
fig.savefig(Path(__file__).resolve().parents[1] / "build/fig03.pdf")
