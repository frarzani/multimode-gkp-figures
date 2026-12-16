from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import comb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"


def main():
    rows = comb.single_rows()
    matched = [
        r
        for r in rows
        if r["observable"] == "inherited"
        and float(r["ansatz_db"]) == float(r["sensor_db"])
        and float(r["sensor_db"]) in [6, 8, 10, 12, 14, 16, 18, 20]
    ]
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    x = np.linspace(6, 20, 180)
    w = comb.width_from_db(x)
    H, B = comb.sensor_factors(w)
    specs = [
        ("square", r"Square, $\hat S_q$", 4 * np.pi, 0.5),
        ("hexagonal", r"Hexagonal, $\hat S_1$", 2 * np.pi / np.sqrt(3), np.sqrt(3)),
    ]
    losses = [
        (1.0, "o", "#333333", "0%"),
        (0.99, "^", "#0072B2", "1%"),
        (0.95, "s", "#D55E00", "5%"),
    ]

    def curves(ax, norm, protocols):
        for protocol in protocols:
            val = H * B if protocol == "reference" else np.exp(-norm * w * w / 4) * B
            ax.plot(
                x,
                comb.effective_db(val, norm),
                color="#555555",
                lw=1.5,
                ls="--" if protocol == "reference" else "-",
                zorder=1,
            )

    def markers(ax, code, protocols):
        for T, shape, color, label in losses:
            for protocol in protocols:
                selected = sorted(
                    [
                        r
                        for r in matched
                        if r["code"] == code
                        and r["protocol"] == protocol
                        and abs(float(r["T"]) - T) < 1e-12
                    ],
                    key=lambda r: float(r["sensor_db"]),
                )
                if len(selected) != 8:
                    raise ValueError(
                        f"missing matched cells {code} {protocol} {T}: {len(selected)}"
                    )
                xx = [
                    float(r["sensor_db"]) + ({1.0: 0.0, 0.99: -0.16, 0.95: 0.16}[T])
                    for r in selected
                ]
                yy = [float(r["effective_squeezing_db"]) for r in selected]
                ax.plot(
                    xx,
                    yy,
                    marker=shape,
                    ls="none",
                    ms=5.8,
                    mew=1.05,
                    color=color,
                    mfc=color if protocol == "reduced" else "white",
                    zorder=3 if protocol == "reduced" else 4,
                )

    legend = [
        Line2D([], [], color="#555555", ls="-", label="Reduced: lossless theory"),
        Line2D([], [], color="#555555", ls="--", label="Reference: lossless theory"),
    ]
    legend += [
        Line2D([], [], marker=m, color=c, ls="none", mfc=c, label=l + " output loss")
        for _, m, c, l in losses
    ]
    legend += [
        Line2D(
            [],
            [],
            marker="o",
            color="#555555",
            ls="none",
            mfc="#555555",
            label="Filled: reduced",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color="#555555",
            ls="none",
            mfc="white",
            label="Hollow: reference",
        ),
    ]
    fig, axes = plt.subplots(
        2,
        2,
        sharex="col",
        figsize=(10.8, 6.58),
        gridspec_kw={"width_ratios": [1.13, 1.0]},
    )
    fig.subplots_adjust(
        left=0.085, right=0.96, bottom=0.171, top=0.945, wspace=0.29, hspace=0.175
    )
    for row, (code, title, norm, ratio) in enumerate(specs):
        ax, gax = axes[row]
        curves(ax, norm, ["reference", "reduced"])
        markers(ax, code, ["reduced", "reference"])
        ax.set_title(f"({chr(97 + 2 * row)}) " + title, loc="left")
        ax.set_xlim(5.6, 20.4)
        ax.set_xticks([6, 8, 10, 12, 14, 16, 18, 20])
        ax.grid(alpha=0.2)

        ax.set_ylabel("Output effective squeezing (dB)")
        grid = np.exp(-norm * w[:, None] ** 2 / 4) * B[None, :]
        gain = comb.effective_db(grid, norm) - comb.effective_db(H * B, norm)[None, :]
        bound = float(np.ceil(np.max(abs(gain))))
        im = gax.imshow(
            gain,
            origin="lower",
            extent=[6, 20, 6, 20],
            aspect="auto",
            cmap="RdBu_r",
            vmin=-bound,
            vmax=bound,
        )
        gax.contour(x, x, gain, levels=[0], colors="black", linewidths=1.1)

        gax.set_xlim(6, 20)
        gax.set_ylim(6, 20)
        gax.set_title(f"({chr(98 + 2 * row)}) Lossless gain", loc="left")

        gax.set_ylabel("Gaussian ansatz squeezing (dB)")
        cb = fig.colorbar(im, ax=gax, fraction=0.045, pad=0.025)
        cb.set_label("Reduced − reference (dB)", fontsize=10)
    axes[1, 0].set_xlabel("Sensor = Gaussian ansatz squeezing (dB)")
    axes[1, 1].set_xlabel("Sensor squeezing (dB)")
    fig.legend(
        handles=legend[:2] + legend[-2:] + legend[2:5],
        loc="lower center",
        bbox_to_anchor=(0.515, 0.002),
        ncol=4,
        frameon=False,
        fontsize=10,
        columnspacing=1.45,
        handlelength=2,
    )
    fig.savefig(OUT / "fig02.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
