from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from fractions import Fraction

import comb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"

grid = list(range(6, 21, 2))
losses = [Fraction(0), Fraction(1, 100), Fraction(1, 20)]
colors = ["#252525", "#0072B2", "#D55E00"]
markers = ["o", "^", "s"]


def mid(p, s, loss, q):
    return comb.ghz(p, s, float(1 - loss), q)


# measured series coincide with their references at every loss
worst = 0.0
for strategy, enforced in [("a", ["E1", "E2", "E3"]), ("b", ["L1", "L2", "L3"])]:
    for q in enforced:
        for loss in losses:
            worst = max(
                worst,
                max(
                    abs(
                        mid(f"half_{strategy}", s, loss, q)
                        - mid(f"reference_{strategy}", s, loss, q)
                    )
                    for s in grid
                ),
            )
assert worst < 1e-9, worst
blocks = [
    (
        "a",
        "Strategy A: inherited local generators",
        ["L1", "L2", "L3"],
        [r"$\hat S_q^{1}$", r"$\hat S_q^{2}$", r"$\hat S_p^{3}$"],
    ),
    (
        "b",
        "Strategy B: inherited collective generators",
        ["E1", "E2", "E3"],
        [r"$Z_1Z_2^{-1}$", r"$Z_2Z_3^{-1}$", r"$X_1X_2X_3$"],
    ),
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)
fig = plt.figure(figsize=(7.0, 3.75))
outer = fig.add_gridspec(
    2, 1, left=0.090, right=0.987, bottom=0.125, top=0.80, hspace=0.62
)
for b, (strategy, heading, probes, titles) in enumerate(blocks):
    sub = outer[b].subgridspec(1, 3, wspace=0.16)
    first = None
    for pi, probe in enumerate(probes):
        ax = fig.add_subplot(sub[0, pi])
        first = first or ax
        for loss, col, mark in zip(losses, colors, markers):
            hy = np.array([mid(f"half_{strategy}", s, loss, probe) for s in grid])
            ry = np.array([mid(f"reference_{strategy}", s, loss, probe) for s in grid])
            ax.plot(
                grid,
                ry,
                color=col,
                ls=(0, (3, 2)),
                lw=1.05,
                marker=mark,
                ms=3.6,
                mfc="white",
                mec=col,
                mew=0.8,
                zorder=3,
            )
            ax.plot(
                grid,
                hy,
                color=col,
                lw=1.1,
                marker=mark,
                ms=3.0,
                mfc=col,
                mec=col,
                mew=0.55,
                zorder=4,
            )
        ax.set_title(titles[pi], loc="left", pad=4)
        ax.set_xlim(5.7, 20.3)
        ax.set_ylim(0, 24)
        ax.set_xticks([6, 10, 14, 18, 20])
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.grid(alpha=0.16, lw=0.45)
        if pi:
            ax.tick_params(labelleft=False)
    bb = first.get_position()
    fig.text(
        0.090, bb.y1 + 0.075, f"({strategy}) {heading}", fontsize=9.5, fontweight="bold"
    )
loss_handles = [
    Line2D([], [], color=c, marker=m, lw=1.1, ms=3.8, label=f"{int(100 * loss)}% loss")
    for loss, c, m in zip(losses, colors, markers)
]
protocol_handles = [
    Line2D([], [], color="#444444", marker="o", lw=1.1, ms=3.8, label="Reduced"),
    Line2D(
        [],
        [],
        color="#444444",
        marker="o",
        mfc="white",
        lw=1.1,
        ls=(0, (3, 2)),
        ms=3.8,
        label="Reference",
    ),
]
fig.legend(
    handles=loss_handles + protocol_handles,
    loc="upper center",
    bbox_to_anchor=(0.545, 0.995),
    ncol=5,
    frameon=False,
    fontsize=8,
    columnspacing=1.6,
    handlelength=2.1,
)
fig.text(0.015, 0.46, "Effective squeezing (dB)", rotation=90, va="center", fontsize=9)
fig.text(0.545, 0.02, "Sensor squeezing (dB)", ha="center", fontsize=9)
fig.savefig(OUT / "fig04.pdf")
print("GHZ maximum measured difference (dB)", worst)
