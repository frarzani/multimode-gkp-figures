from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
DATA = ROOT / "data"

ROOT_PI = np.sqrt(np.pi)


def db_of_chi(z):
    return -10 * np.log10(-np.log(np.abs(z)) / np.pi)


def grid(u, input_db, points, half_length=64.0):
    """Independent Fourier-grid spinor evolution in Hastrup (X,P) coordinates."""
    r = input_db * np.log(10) / 20
    width = np.exp(-r)
    x = np.linspace(-half_length, half_length, points, endpoint=False)
    dx = x[1] - x[0]
    p = 2 * np.pi * np.fft.fftfreq(points, d=dx)
    psi = np.zeros((2, points), complex)
    psi[0] = np.exp(-x * x / (2 * width * width)) / (np.pi * width * width) ** 0.25
    n = len(u)
    v = [-ROOT_PI * 2 ** (n - 1)] + [ROOT_PI * 2 ** (n - k) for k in range(2, n + 1)]
    w = [-ROOT_PI / 4 * 2 ** (-(n - k)) for k in range(1, n)] + [ROOT_PI / 4]
    for k in range(n):
        for angle, pauli in [(u[k] * x, "y"), (v[k] * p, "x"), (w[k] * x, "y")]:
            if pauli == "x":
                psi = np.fft.fft(psi, axis=1, norm="ortho")
            a, b = psi.copy()
            c, s = np.cos(angle), np.sin(angle)
            psi = (
                np.array([c * a + s * b, c * b - s * a])
                if pauli == "y"
                else np.array([c * a + 1j * s * b, c * b + 1j * s * a])
            )
            if pauli == "x":
                psi = np.fft.ifft(psi, axis=1, norm="ortho")
    prob = np.sum(abs(psi) ** 2, axis=0)
    norm = float(dx * prob.sum())
    fp = np.fft.fft(psi, axis=1, norm="ortho")
    pp = np.sum(abs(fp) ** 2, axis=0)
    chi = (
        np.array(
            [
                dx * np.sum(prob * np.exp(2j * ROOT_PI * x)),
                dx * np.sum(pp * np.exp(2j * ROOT_PI * p)),
            ]
        )
        / norm
    )
    return chi, dict(
        norm_error=abs(norm - 1),
        edge_probability=float(dx * (prob[:16].sum() + prob[-16:].sum())),
    )


def grid_expectations(u, z):
    result, errs = grid(u, z, 8192)
    assert max(errs.values()) < 1e-10
    return result


class EnforcedStripes(HandlerBase):
    """One legend key containing the four enforced-curve colors."""

    def create_artists(
        self, legend, colors, xdescent, ydescent, width, height, fontsize, trans
    ):
        return [
            Line2D(
                [-xdescent, width - xdescent],
                [y - ydescent, y - ydescent],
                color=color,
                lw=1.3,
                transform=trans,
            )
            for color, y in zip(colors, np.linspace(height, 0.0, len(colors)))
        ]


def main(data, out):
    parameters = json.loads((data / "pulses.json").read_text())
    rows = []
    for n in range(1, 5):
        for z in range(26):
            inherited, enforced = db_of_chi(
                grid_expectations(parameters[str(n)]["u"], z)
            )
            assert abs(inherited - z) < 1e-8
            rows.append(
                dict(input_db=z, inherited_db=inherited, enforced_db=enforced, N=n)
            )
    (out / "single_pulse.json").write_text(json.dumps(rows, indent=2))
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.6, 3.15))
    x = np.array([r["input_db"] for r in rows if r["N"] == 1])
    ax.plot(x, x, color="C0", lw=2, label=r"inherited $\hat S_q$")
    colors = {1: "C3", 2: "C2", 3: "C4", 4: "C5"}
    balance = []
    for n in (1, 2, 3, 4):
        series = [r for r in rows if r["N"] == n]
        y = np.array([r["enforced_db"] for r in series])
        ax.plot(x, y, color=colors[n], lw=1.3, ls="-")
        label_x = 21.0 if n == 4 else 24.8
        ax.annotate(
            f"$N={n}$",
            xy=(label_x, y[-1]),
            xytext=(0, 5),
            textcoords="offset points",
            fontsize=7,
            color=colors[n],
            va="bottom",
            ha="right",
        )
        u = parameters[str(n)]["u"]
        f = lambda z: float(db_of_chi(grid_expectations(u, z))[1]) - z
        xb = brentq(f, 0.0, 25.0, xtol=1e-9)
        balance.append({"N": n, "input_db": xb, "equality_residual_db": f(xb)})
        ax.plot(
            [xb],
            [xb],
            "o",
            color="0.3",
            ms=4.5,
            zorder=4,
            label="balance point" if n == 1 else None,
        )
    ax.set(
        xlim=(0, 27),
        ylim=(0, 27),
        xlabel="Gaussian input squeezing (dB)",
        ylabel="Output effective squeezing (dB)",
    )
    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    right.grid(False)
    right.set_yticks([parameters[str(n)]["asymptotic_db"] for n in (1, 2, 3, 4)])
    right.set_yticklabels(
        [f"{parameters[str(n)]['sensor_db']:.1f}" for n in (1, 2, 3, 4)], fontsize=7
    )
    right.set_ylabel("Equivalent GKP-ancilla squeezing (dB)", fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        [handles[0], tuple(colors.values()), handles[1]],
        [labels[0], r"complementary $\hat S_p$", labels[1]],
        handler_map={tuple: EnforcedStripes()},
        handleheight=1.5,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        borderaxespad=0.0,
        frameon=False,
        fontsize=7,
        ncol=2,
        columnspacing=1.0,
        handlelength=2.0,
        handletextpad=0.5,
    )
    fig.tight_layout()
    fig.savefig(out / "fig12.pdf")
    print("Single-mode balance points", balance)


if __name__ == "__main__":
    main(DATA, OUT)
