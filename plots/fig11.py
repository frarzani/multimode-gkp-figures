from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import csv

import matplotlib.pyplot as plt
import numpy as np
from comb import effective_db, sensor_factors, width_from_db
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
DATA = ROOT / "data"

ANALYSIS = DATA / "bell_mc.csv"
CURVE_DB_MIN = 5.5
CURVE_DB_MAX = 20.5
CURVE_X_MAX = 24.0
MC_GRID_DB = np.asarray([6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
BETA_NORM_SQ = 2.0 * np.pi
FIXED = "fixed-lattice-gaussian-envelope-v1"
PASSIVE = "passive-equal-squeezer"
RESOURCE_COLORS = {
    6.0: "#D55E00",
    8.0: "#E69F00",
    10.0: "#009E73",
    12.0: "#56B4E9",
    14.0: "#0072B2",
    16.0: "#CC79A7",
    18.0: "#8C564B",
    20.0: "#6A3D9A",
}


def load_validated_rows():
    with ANALYSIS.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 64:
        raise RuntimeError(f"expected 64 normalized campaign cells, found {len(rows)}")

    lookup: dict[tuple[float, float], dict] = {}
    for row in rows:
        if row["family"] != FIXED or row["resource_ansatz"] != PASSIVE:
            raise RuntimeError(f"unexpected campaign arm in {row['cell_id']}")
        for key in (
            "resource_db",
            "sensor_db",
            "output_effective_squeezing_db",
            "exact_output_effective_squeezing_db",
            "pointwise_95_half_width_db",
        ):
            row[key] = float(row[key])
        row["shots"] = int(row["shots"])
        if row["shots"] != 512 or row["production_gate"] != "True":
            raise RuntimeError(f"invalid production cell {row['cell_id']}")
        key = (row["resource_db"], row["sensor_db"])
        if key in lookup:
            raise RuntimeError(f"duplicate normalized cell {key}")
        lookup[key] = row

    expected = {
        (float(resource_db), float(sensor_db))
        for resource_db in MC_GRID_DB
        for sensor_db in MC_GRID_DB
    }
    if set(lookup) != expected:
        raise RuntimeError("normalized campaign does not contain the complete 8x8 grid")
    return lookup


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.0,
            "pdf.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.45,
        }
    )


def main() -> int:
    lookup = load_validated_rows()
    configure_matplotlib()

    fine_sensor = np.linspace(CURVE_DB_MIN, CURVE_DB_MAX, 400)
    fine_resource = np.linspace(CURVE_DB_MIN, CURVE_DB_MAX, 400)
    sensor_width = width_from_db(fine_sensor)
    resource_width = width_from_db(fine_resource)
    direct_factor, backaction_factor = sensor_factors(sensor_width)
    reference_expectation = direct_factor * backaction_factor
    reference_db = effective_db(reference_expectation, BETA_NORM_SQ)

    exact_residuals = []
    for resource_db in MC_GRID_DB:
        delta = float(width_from_db(resource_db))
        for sensor_db in MC_GRID_DB:
            _, g_cell = sensor_factors(np.asarray([float(width_from_db(sensor_db))]))
            exact = float(
                effective_db(
                    np.exp(-np.pi * delta**2 / 2.0) * g_cell,
                    BETA_NORM_SQ,
                )[0]
            )
            stored = lookup[(float(resource_db), float(sensor_db))][
                "exact_output_effective_squeezing_db"
            ]
            exact_residuals.append(abs(exact - stored))
    maximum_exact_residual_db = float(max(exact_residuals))
    if maximum_exact_residual_db > 1.0e-10:
        raise RuntimeError(
            "analytical curves disagree with validated exact Bell values: "
            f"{maximum_exact_residual_db:.3e} dB"
        )

    fig = plt.figure(figsize=(7.5, 3.05))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.38, 1.0),
        left=0.073,
        right=0.90,
        bottom=0.17,
        top=0.90,
        wspace=0.34,
    )
    curve_ax = fig.add_subplot(grid[0, 0])
    gain_ax = fig.add_subplot(grid[0, 1])

    curve_ax.plot(
        fine_sensor,
        reference_db,
        color="black",
        lw=2.0,
        alpha=0.76,
        label="reference protocol",
        zorder=2,
    )
    label_sensor_db = CURVE_DB_MAX
    _, label_backaction = sensor_factors(
        np.asarray([float(width_from_db(label_sensor_db))])
    )
    for resource_db in MC_GRID_DB:
        resource_db = float(resource_db)
        color = RESOURCE_COLORS[resource_db]
        delta = float(width_from_db(resource_db))
        analytical = effective_db(
            np.exp(-np.pi * delta**2 / 2.0) * backaction_factor,
            BETA_NORM_SQ,
        )
        curve_ax.plot(fine_sensor, analytical, color=color, lw=1.35, zorder=2.5)
        selected = [lookup[(resource_db, float(sensor_db))] for sensor_db in MC_GRID_DB]
        values = np.asarray([row["output_effective_squeezing_db"] for row in selected])
        errors = np.asarray([row["pointwise_95_half_width_db"] for row in selected])
        curve_ax.errorbar(
            MC_GRID_DB,
            values,
            yerr=errors,
            fmt="o",
            ms=3.6,
            mfc=color,
            mec="white",
            mew=0.45,
            color=color,
            capsize=1.4,
            elinewidth=0.65,
            ls="none",
            zorder=5,
        )
        label_y = float(
            effective_db(
                np.exp(-np.pi * delta**2 / 2.0) * label_backaction,
                BETA_NORM_SQ,
            )[0]
        )
        curve_ax.text(
            20.68,
            label_y,
            rf"$s_A={resource_db:g}$ dB",
            color=color,
            fontsize=6.2,
            ha="left",
            va="center",
            clip_on=False,
            zorder=7,
        )

    matched = effective_db(
        np.exp(-np.pi * sensor_width**2 / 2.0) * backaction_factor,
        BETA_NORM_SQ,
    )
    curve_ax.plot(
        fine_sensor,
        matched,
        color="#7A5195",
        lw=1.45,
        ls=(0, (5, 3)),
        label=r"matched $s_A=s_S$",
        zorder=4,
    )
    curve_ax.set(
        xlim=(CURVE_DB_MIN, CURVE_X_MAX),
        ylim=(2.0, 19.5),
        xlabel=r"sensor squeezing $s_S=-20\log_{10}\Delta_S$ (dB)",
        ylabel="output effective squeezing (dB)",
        title=r"(a) Output, $X_1X_2$",
    )
    curve_ax.set_xticks([6.0, 10.0, 14.0, 18.0, 20.0])
    curve_ax.set_yticks([4.0, 8.0, 12.0, 16.0])
    curve_handles, curve_labels = curve_ax.get_legend_handles_labels()
    curve_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            markersize=4.2,
            markerfacecolor="0.35",
            markeredgecolor="white",
            markeredgewidth=0.5,
            color="none",
        )
    )
    curve_labels.append("Monte Carlo")
    curve_ax.legend(
        curve_handles,
        curve_labels,
        loc="upper left",
        frameon=False,
        handlelength=2.0,
        borderaxespad=0.2,
    )

    reduced_grid = (
        np.exp(-np.pi * resource_width[:, None] ** 2 / 2.0) * backaction_factor[None, :]
    )
    reference_grid = np.broadcast_to(reference_expectation[None, :], reduced_grid.shape)
    gain = effective_db(reduced_grid, BETA_NORM_SQ) - effective_db(
        reference_grid, BETA_NORM_SQ
    )
    vmax = float(np.max(np.abs(gain)))
    image = gain_ax.pcolormesh(
        fine_sensor,
        fine_resource,
        gain,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )
    boundary = (
        np.exp(-np.pi * resource_width[:, None] ** 2 / 2.0) - direct_factor[None, :]
    )
    gain_ax.contour(
        fine_sensor,
        fine_resource,
        boundary,
        levels=[0.0],
        colors="black",
        linewidths=1.05,
    )
    gain_ax.plot(fine_sensor, fine_sensor, color="black", ls="--", lw=0.85)

    mc_gain = np.empty((len(MC_GRID_DB), len(MC_GRID_DB)))
    for ri, resource_db in enumerate(MC_GRID_DB):
        for si, sensor_db in enumerate(MC_GRID_DB):
            reduced_mc = lookup[(float(resource_db), float(sensor_db))][
                "output_effective_squeezing_db"
            ]
            h_cell, g_cell = sensor_factors(
                np.asarray([float(width_from_db(sensor_db))])
            )
            reference_exact = float(effective_db(h_cell * g_cell, BETA_NORM_SQ)[0])
            mc_gain[ri, si] = reduced_mc - reference_exact
    gain_ax.scatter(
        np.tile(MC_GRID_DB, len(MC_GRID_DB)),
        np.repeat(MC_GRID_DB, len(MC_GRID_DB)),
        c=mc_gain.ravel(),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=18,
        marker="o",
        edgecolors="white",
        linewidths=0.48,
        zorder=5,
    )
    gain_ax.set(
        xlim=(CURVE_DB_MIN, CURVE_DB_MAX),
        ylim=(CURVE_DB_MIN, CURVE_DB_MAX),
        xlabel=r"sensor squeezing $s_S=-20\log_{10}\Delta_S$ (dB)",
        ylabel=r"ansatz squeezing $s_A$ (dB)",
        title="(b) Reduced $-$ reference",
    )
    gain_ax.set_aspect("equal", adjustable="box")
    gain_ax.set_xticks([6.0, 10.0, 14.0, 18.0, 20.0])
    gain_ax.set_yticks([6.0, 10.0, 14.0, 18.0, 20.0])
    gain_ax.legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.05, label="exact boundary"),
            Line2D(
                [0], [0], color="black", lw=0.85, ls="--", label="leading crossover"
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                markersize=4.2,
                markerfacecolor="0.75",
                markeredgecolor="white",
                markeredgewidth=0.5,
                color="none",
                label="Monte Carlo",
            ),
        ],
        loc="upper left",
        frameon=False,
        borderaxespad=0.25,
        handlelength=2.0,
    )
    divider = make_axes_locatable(gain_ax)
    colorbar_ax = divider.append_axes("right", size="4.5%", pad=0.055)
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("gain over reference (dB)")
    fig.savefig(OUT / "fig11.pdf")
    print("Maximum exact Bell residual (dB)", maximum_exact_residual_db)


if __name__ == "__main__":
    main()
