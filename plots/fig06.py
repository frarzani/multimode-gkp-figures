from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
DATA = ROOT / "data"

CSV_NAME = "bell_noiseless_native_values.csv"
REQUIRED_R = [0.0, 0.25, 0.5, 1.0, 1.25, 1.5]
BASIS = {
    "eth": ["P_plus", "P_minus", "Q_plus", "Q_minus"],
    "half": ["P_plus", "Q_minus", "S_p1", "S_q2"],
}


def make(source_dir: Path, out: Path):
    source = source_dir / CSV_NAME
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 96
    keys = [
        (row["protocol"], int(row["N"]), float(row["r"]), row["generator"])
        for row in rows
    ]
    expected = {
        (p, n, r, g)
        for p in BASIS
        for n in [2, 3]
        for r in REQUIRED_R
        for g in BASIS[p]
    }
    assert len(keys) == len(set(keys)) and set(keys) == expected
    assert all(row["source_gate"] == "PASS" for row in rows)
    reconstruction = 0.0
    for row in rows:
        chi = complex(float(row["chi_real"]), float(row["chi_imag"]))
        norm2 = float(row["beta_norm_squared"])
        v = -2 * math.log(abs(chi)) / norm2
        db = -10 * math.log10(2 * v)
        reconstruction = max(reconstruction, abs(db - float(row["effective_db"])))
        assert abs(float(row["input_db"]) - 20 * float(row["r"]) / math.log(10)) < 1e-12
    assert reconstruction < 1e-11
    inherited = [row for row in rows if row["role"] == "inherited"]
    inh_input = max(
        abs(float(row["effective_db"]) - float(row["input_db"])) for row in inherited
    )
    inh_spread = max(
        max(float(row["effective_db"]) for row in inherited if float(row["r"]) == r)
        - min(float(row["effective_db"]) for row in inherited if float(row["r"]) == r)
        for r in REQUIRED_R
    )
    enforced_spread = max(
        abs(
            float(
                next(
                    row
                    for row in rows
                    if (
                        row["protocol"],
                        int(row["N"]),
                        float(row["r"]),
                        int(row["native_index"]),
                    )
                    == (p, n, r, 2)
                )["effective_db"]
            )
            - float(
                next(
                    row
                    for row in rows
                    if (
                        row["protocol"],
                        int(row["N"]),
                        float(row["r"]),
                        int(row["native_index"]),
                    )
                    == (p, n, r, 3)
                )["effective_db"]
            )
        )
        for p in BASIS
        for n in [2, 3]
        for r in REQUIRED_R
    )
    assert inh_input < 1e-9 and inh_spread < 1e-9 and enforced_spread < 1e-9
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    fig.subplots_adjust(left=0.17, right=0.978, bottom=0.15, top=0.80)
    colors = {2: "#985197", 3: "#C76E00"}
    styles = {"eth": (0, (4, 2.5)), "half": "-"}
    markers = {2: "o", 3: "s"}
    plotted = []
    # One saved representative of the numerically coincident inherited directions.
    common = sorted(
        (
            row
            for row in rows
            if row["protocol"] == "eth"
            and row["N"] == "2"
            and row["native_index"] == "0"
        ),
        key=lambda x: float(x["r"]),
    )
    ax.plot(
        [float(row["input_db"]) for row in common],
        [float(row["effective_db"]) for row in common],
        color="#007F84",
        lw=1.35,
        marker="D",
        ms=3.2,
        mfc="white",
        mew=0.8,
        zorder=4,
    )
    plotted.append(
        {
            "protocol": "shared_inherited",
            "selected_rows": [
                {
                    "protocol": r["protocol"],
                    "N": int(r["N"]),
                    "r": float(r["r"]),
                    "generator": r["generator"],
                }
                for r in common
            ],
        }
    )
    for p in ["eth", "half"]:
        for n in [2, 3]:
            series = sorted(
                (
                    row
                    for row in rows
                    if row["protocol"] == p
                    and int(row["N"]) == n
                    and row["native_index"] == "2"
                ),
                key=lambda x: float(x["r"]),
            )
            ax.plot(
                [float(row["input_db"]) for row in series],
                [float(row["effective_db"]) for row in series],
                color=colors[n],
                lw=1.35,
                ls=styles[p],
                marker=markers[n],
                ms=3.3,
                mfc="white",
                mew=0.85,
                zorder=3,
            )
            plotted.append(
                {
                    "protocol": p,
                    "N": n,
                    "role": "enforced",
                    "selected_rows": [
                        {
                            "protocol": r["protocol"],
                            "N": int(r["N"]),
                            "r": float(r["r"]),
                            "generator": r["generator"],
                        }
                        for r in series
                    ],
                }
            )
    ax.set_xlim(-0.22, 14.0)
    ax.set_ylim(-0.45, 18.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel("Gaussian input squeezing (dB)", labelpad=4)
    ax.set_ylabel("Effective squeezing (dB)", labelpad=4)
    ax.tick_params(direction="out", length=3, pad=3)
    ax.grid(color="#E0E4E6", lw=0.4)
    ax.set_axisbelow(True)
    fig.legend(
        handles=[
            Line2D(
                [], [], color="#333333", lw=1.4, ls="-", label="Entangle-then-encode"
            ),
            Line2D(
                [],
                [],
                color="#333333",
                lw=1.4,
                ls=styles["eth"],
                label="Encode-then-entangle",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=2.2,
        columnspacing=1.1,
        handletextpad=0.5,
        borderpad=0,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color="#007F84",
                lw=1.3,
                marker="D",
                ms=3.2,
                mfc="white",
                mew=0.8,
                label="Inherited (shared)",
            ),
            Line2D(
                [],
                [],
                color=colors[2],
                lw=1.3,
                marker="o",
                ms=3.2,
                mfc="white",
                mew=0.8,
                label=r"$N=2$",
            ),
            Line2D(
                [],
                [],
                color=colors[3],
                lw=1.3,
                marker="s",
                ms=3.2,
                mfc="white",
                mew=0.8,
                label=r"$N=3$",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.908),
        ncol=3,
        frameon=False,
        fontsize=7.8,
        handlelength=1.6,
        columnspacing=1.0,
        handletextpad=0.45,
        borderpad=0,
    )
    # The second legend's depth colors apply to enforced directions; the caption lists each basis.
    fig.savefig(out / "fig06.pdf")
    print("Bell pulse conversion error (dB)", reconstruction)


if __name__ == "__main__":
    make(DATA, OUT)
