from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import comb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"

rows = comb.single_rows()
fixed = [6, 10, 14, 20]
grid = [6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20]
selected = [
    r for r in rows if r["observable"] == "inherited" and float(r["ansatz_db"]) in fixed
]
assert len(selected) == 576
colors = {1.0: "#303030", 0.99: "#0072B2", 0.95: "#D55E00"}
markers = {1.0: "o", 0.99: "^", 0.95: "s"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 11.5,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
fig, axes = plt.subplots(2, 4, figsize=(9.4, 5.1), sharex=True, sharey="row")
fig.subplots_adjust(
    left=0.085, right=0.99, top=0.935, bottom=0.215, wspace=0.12, hspace=0.32
)
x = np.linspace(6, 20, 250)
h, b = comb.sensor_factors(comb.width_from_db(x))
residuals = []
db_residuals = []
for row, (code, label, norm) in enumerate(
    [
        ("square", "Square", 4 * np.pi),
        ("hexagonal", "Hexagonal", 2 * np.pi / np.sqrt(3)),
    ]
):
    for col, ansatz in enumerate(fixed):
        ax = axes[row, col]
        delta = 10 ** (-ansatz / 20)
        for T in [1.0, 0.99, 0.95]:
            for protocol in ["reference", "reduced"]:
                pts = sorted(
                    [
                        r
                        for r in selected
                        if r["code"] == code
                        and r["protocol"] == protocol
                        and float(r["ansatz_db"]) == ansatz
                        and float(r["T"]) == T
                    ],
                    key=lambda r: float(r["sensor_db"]),
                )
                xx = np.array([float(r["sensor_db"]) for r in pts])
                yy = np.array([float(r["effective_squeezing_db"]) for r in pts])
                assert xx.tolist() == grid
                beta = np.array([float(pts[0]["beta_q"]), float(pts[0]["beta_p"])])
                chi = np.array(
                    [complex(float(r["chi_real"]), float(r["chi_imag"])) for r in pts]
                )
                np.testing.assert_allclose(
                    yy,
                    -10 * np.log10(-4 * np.log(abs(chi)) / np.dot(beta, beta)),
                    atol=1e-12,
                    rtol=0,
                )
                style = "--" if protocol == "reference" else "-"
                if T == 1.0:
                    expected = (
                        h * b
                        if protocol == "reference"
                        else np.exp(-norm * delta**2 / 4) * b
                    )
                    ax.plot(
                        x,
                        comb.effective_db(expected, norm),
                        color=colors[T],
                        ls=style,
                        lw=1.5,
                        zorder=2,
                    )
                    hh, bb = comb.sensor_factors(comb.width_from_db(xx))
                    check = (
                        hh * bb
                        if protocol == "reference"
                        else np.exp(-norm * delta**2 / 4) * bb
                    )
                    residuals.extend(abs(chi - check))
                    db_residuals.extend(abs(yy - comb.effective_db(check, norm)))
                else:
                    ax.plot(xx, yy, color=colors[T], ls=style, lw=1.4, zorder=2)
                ax.plot(
                    xx,
                    yy,
                    ls="none",
                    marker=markers[T],
                    ms=3.5,
                    mew=0.8,
                    color=colors[T],
                    mfc="white" if protocol == "reference" else colors[T],
                    zorder=4 if protocol == "reference" else 3,
                )
        ax.set_title(f"({chr(97 + 4 * row + col)}) {ansatz} dB", loc="left", pad=9)
        ax.set_xlim(5.6, 20.4)
        ax.set_xticks([6, 10, 14, 20])
        ax.grid(alpha=0.17)
        if col == 0:
            ax.set_ylabel(label + "\nEffective squeezing (dB)")
        ax.set_yticks([0, 5, 10, 15, 20] if row == 0 else [0, 5, 10, 15])
fig.supxlabel("GKP-ancilla squeezing (dB)", y=0.115, fontsize=12)
legend = [
    Line2D([], [], color="#333333", ls="-", marker="o", mfc="#333333", label="Reduced"),
    Line2D(
        [], [], color="#333333", ls="--", marker="o", mfc="white", label="Reference"
    ),
]
legend += [
    Line2D([], [], color=colors[T], ls="none", marker=markers[T], label=label)
    for T, label in [(1.0, "0% loss"), (0.99, "1% loss"), (0.95, "5% loss")]
]
fig.legend(
    handles=legend,
    loc="lower center",
    bbox_to_anchor=(0.53, 0.015),
    ncol=5,
    frameon=False,
    fontsize=11,
    handlelength=2.5,
    columnspacing=1.4,
)
fig.savefig(OUT / "fig09.pdf", bbox_inches="tight")
assert max(residuals) < 1e-10
print("Lossless analytic grid cross-check, max error (dB)", max(db_residuals))
