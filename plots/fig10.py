from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import comb
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"

GRID = tuple(range(6, 21, 2))
TS = (1, 0.99, 0.95)
OBS = ("X", "Z", "Sp1", "Sq2")
COLORS = {6: "#D55E00", 10: "#009E73", 14: "#0072B2", 20: "#7A4BA0"}
LABELS = dict(
    X=r"$X_1X_2$",
    Z=r"$Z_1Z_2^{-1}$",
    Sp1=r"$\hat S_p^1=e^{i2\sqrt{\pi}q_1}$",
    Sq2=r"$\hat S_q^2=e^{-i2\sqrt{\pi}p_2}$",
)


def main():
    selected = []

    def curve(p, a, t, o):
        selected.extend((p, a, s, t, o) for s in GRID)
        return [comb.bell(p, a, s, t, o) for s in GRID]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 11,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 220,
            "axes.edgecolor": "#777777",
            "text.color": "#222222",
            "axes.labelcolor": "#222222",
            "xtick.color": "#444444",
            "ytick.color": "#444444",
        }
    )
    fig, axes = plt.subplots(4, 3, figsize=(11.0, 9.6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.103, right=0.983, bottom=0.065, top=0.880, hspace=0.24, wspace=0.14
    )
    handles = [
        Line2D(
            [],
            [],
            color=c,
            lw=1.45,
            marker="o",
            ms=3.6,
            label=rf"Reduced: $s_A={a}$ dB",
        )
        for a, c in COLORS.items()
    ]
    handles += [
        Line2D(
            [],
            [],
            color="#151515",
            ls="--",
            lw=1.8,
            marker="D",
            mfc="white",
            ms=4.0,
            label="Standard: two qunaughts + BS",
        ),
        Line2D(
            [],
            [],
            color="#666666",
            ls=":",
            lw=1.8,
            marker="s",
            mfc="white",
            ms=3.6,
            label="Reference: four measurements",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.992),
        ncol=3,
        frameon=False,
        fontsize=9,
        columnspacing=2.0,
        handlelength=2.8,
        labelspacing=0.85,
    )
    for row, o in enumerate(OBS):
        for col, T in enumerate(TS):
            ax = axes[row, col]
            for a, c in COLORS.items():
                ax.plot(
                    GRID,
                    curve("reduced", a, T, o),
                    color=c,
                    lw=1.35,
                    marker="o",
                    ms=3.0,
                    zorder=3,
                )
            ax.plot(
                GRID,
                curve("reference", None, T, o),
                color="#666666",
                ls=":",
                lw=1.8,
                marker="s",
                ms=3.5,
                mfc="white",
                mew=0.9,
                zorder=4,
            )
            ax.plot(
                GRID,
                curve("standard", None, T, o),
                color="#151515",
                ls="--",
                lw=1.8,
                marker="D",
                ms=4.0,
                mfc="white",
                mew=1.0,
                zorder=5,
            )
            ax.text(
                0.035,
                0.95,
                f"({chr(97 + 3 * row + col)})",
                transform=ax.transAxes,
                va="top",
                fontweight="bold",
                fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.2),
                zorder=6,
            )
            if row >= 2:
                ax.text(
                    0.055,
                    0.79,
                    "Reduced = reference\n(all $s_A$)",
                    transform=ax.transAxes,
                    fontsize=8,
                    color="#555555",
                    va="top",
                )
            if row == 0:
                ax.set_title(
                    f"{round(100 * (1 - T))}% output loss  " + rf"($\tau={T:g}$)",
                    pad=10,
                )
            if col == 0:
                ax.set_ylabel(LABELS[o] + "\nEffective squeezing (dB)", labelpad=9)
            ax.set_xlim(5.5, 20.5)
            ax.set_ylim(0, 24)
            ax.set_xticks(GRID)
            ax.set_yticks((0, 5, 10, 15, 20))
            ax.grid(axis="y", color="#E1E4E6", lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", length=3, width=0.6)
            if row == 3:
                ax.set_xlabel(r"Qunaught / sensor squeezing $s_S$ (dB)", labelpad=7)
    assert len(set(selected)) == len(selected) == 576
    fig.savefig(OUT / "fig10.pdf")


if __name__ == "__main__":
    main()
