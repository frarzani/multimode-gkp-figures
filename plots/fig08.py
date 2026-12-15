from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
DATA = ROOT / "data"

FIG = OUT
SQ = np.sqrt(np.pi)
TEAL, ORANGE = "#006963", "#ad4512"
DASH = (0, (4.0, 2.2))
XLAB = [
    r"$(p_1+p_2)/\sqrt{\pi}$",
    r"$(p_3+p_4)/\sqrt{\pi}$",
    r"$(q_1+q_2+q_3+q_4)/\sqrt{\pi}$",
    r"$(p_1+p_3)/\sqrt{\pi}$",
]
TITLES = [r"$X_1X_2$", r"$X_3X_4$", r"$Z_1Z_2Z_3Z_4$", r"$X_L=X_1X_3$"]
XLIM = [5.5, 5.5, 11.0, 5.5]


def density(chi, freq, period, u):
    amp = np.exp(-1j * np.outer(freq[1:] * SQ, u))
    return (chi[:, :1].real + 2 * (chi[:, 1:] @ amp).real) / period


def check():
    # The variable u is the measured quadrature in units of sqrt(pi).
    def verify(chi, freq, period):
        u = np.arange(-period / 2, period / 2, 0.01)
        assert np.allclose(freq, 2 * np.pi * np.arange(len(freq)) / (period * SQ))
        assert np.allclose(chi[:, 0], 1, atol=1e-5)
        den = density(chi, freq, period, u)
        assert np.isfinite(den).all()
        assert np.allclose(den.sum(axis=1) * 0.01, 1, atol=1e-4)
        assert den.min() > -1e-5, den.min()

    for tag in ("noiseless_engine", "Nord", "Yale"):
        a = np.load(DATA / f"density_reduced_{tag}.npz")
        verify(a["chi"], a["freq"], float(a["period"]))
    s = np.load(DATA / "sum_route_curves.npz")
    z = np.load(DATA / "sum_route_s.npz")
    for dev in ("Nord", "Yale"):
        for tag in ("noiseless", "noisy"):
            verify(z[f"{dev}_{tag}_chi"][None, :], z["freq"], float(z["period"]))
        verify(
            s[f"{dev}_noisy_chi"],
            s[f"{dev}_noisy_freq"],
            float(s[f"{dev}_noisy_period"]),
        )
        u = s[f"{dev}_noiseless_u"]
        den = s[f"{dev}_noiseless_density"]
        assert np.isfinite(den).all() and den.min() > -1e-5
        assert np.allclose(den.sum(axis=1) * (u[1] - u[0]), 1, atol=1e-4)
    print("Surface-code marginal checks passed")


def draw():
    u = np.arange(-1200, 1201) * 0.01
    a = np.load(DATA / "density_reduced_noiseless_engine.npz")
    quiet = density(a["chi"], a["freq"], float(a["period"]), u)
    s = np.load(DATA / "sum_route_curves.npz")
    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "mathtext.fontset": "cm",
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
        }
    )
    zs = np.load(DATA / "sum_route_s.npz")
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.0), sharex="col")
    fig.subplots_adjust(
        left=0.075, right=0.99, top=0.83, bottom=0.15, wspace=0.28, hspace=0.22
    )
    xlim = XLIM
    for i, dev in enumerate(("Nord", "Yale")):
        t = np.load(DATA / f"density_reduced_{dev}.npz")
        noisy = density(t["chi"], t["freq"], float(t["period"]), u)
        sn = density(
            s[f"{dev}_noisy_chi"],
            s[f"{dev}_noisy_freq"],
            float(s[f"{dev}_noisy_period"]),
            u,
        )
        su, sq = s[f"{dev}_noiseless_u"], s[f"{dev}_noiseless_density"]
        # third column: the imposed sum s, SUM route from stored characteristic functions (both noise settings)
        zq = density(
            zs[f"{dev}_noiseless_chi"][None, :], zs["freq"], float(zs["period"]), u
        )[0]
        zn = density(
            zs[f"{dev}_noisy_chi"][None, :], zs["freq"], float(zs["period"]), u
        )[0]
        for j, ax in enumerate(axes[i]):
            # SUM transverse data store columns 1, 2 and 4 consecutively.
            idx = (0, 1, None, 2)[j]
            if j == 2:
                ax.plot(
                    u,
                    zq,
                    color=ORANGE,
                    lw=1.15,
                    ls=DASH,
                    dash_capstyle="butt",
                    zorder=2,
                )
                ax.plot(u, zn, color=ORANGE, lw=1.05, zorder=3)
            else:
                ax.plot(
                    su,
                    sq[idx],
                    color=ORANGE,
                    lw=1.15,
                    ls=DASH,
                    dash_capstyle="butt",
                    zorder=2,
                )
                ax.plot(u, sn[idx], color=ORANGE, lw=1.05, zorder=3)
            ax.plot(
                u,
                quiet[j],
                color=TEAL,
                lw=1.15,
                ls=DASH,
                dash_capstyle="butt",
                zorder=4,
            )
            ax.plot(u, noisy[j], color=TEAL, lw=1.05, zorder=5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-xlim[j], xlim[j])
            ax.set_xticks([-8, -4, 0, 4, 8] if xlim[j] > 6 else [-4, -2, 0, 2, 4])
            peak = max(
                np.max(l.get_ydata()[np.abs(l.get_xdata()) <= xlim[j]])
                for l in ax.get_lines()
            )
            ax.set_ylim(0, 1.06 * peak)
            ax.tick_params(pad=1.5)
            if i == 1:
                ax.set_xlabel(XLAB[j], labelpad=1.5)
            if i == 0:
                ax.set_title(TITLES[j], fontsize=8.5, pad=3)
        axes[i, 0].set_ylabel(f"{dev}\ndensity", labelpad=2)
    handles = [
        Line2D(
            [], [], color=TEAL, lw=1.3, ls=DASH, label="reduced protocol, noiseless"
        ),
        Line2D([], [], color=TEAL, lw=1.3, label="reduced protocol, noisy"),
        Line2D([], [], color=ORANGE, lw=1.3, ls=DASH, label="SUM route, noiseless"),
        Line2D([], [], color=ORANGE, lw=1.3, label="SUM route, noisy"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 1.005),
        ncol=4,
        frameon=False,
        handlelength=2.4,
        handletextpad=0.5,
        columnspacing=1.3,
        fontsize=7.5,
    )
    fig.savefig(FIG / "fig08.pdf")


if __name__ == "__main__":
    check()
    draw()
