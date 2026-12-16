# Multimode GKP preparation figures

This package builds the 14 figures for *Preparing Gottesman–Kitaev–Preskill code states enforcing only half of the stabilizers*. The figure numbers follow the manuscript with the four-mode circuit-QED example in Section VII.

To generate the data behind Figs. 8 and 11 and Table II, see the [Bell Monte Carlo and circuit-QED simulations](paper_simulations/README.md). The quick build below uses the archived outputs.

## Reproduce the figures

Use Python 3.13 and a TeX installation with pdfLaTeX, standalone, TikZ, Latin Modern, AMS fonts and bm. The tested setup uses CPython 3.13.12 and TeX Live 2026. Run from this directory.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The build verifies the input SHA-256 digests, compiles each circuit, runs the numerical checks and writes `build/fig01.pdf` through `build/fig14.pdf`, `build/single_pulse.json` and `build/SHA256SUMS`. It runs offline after installation. Keep assertions enabled. Use `python` from the virtual environment if it is already active. The build takes place in a temporary directory, so an earlier output cannot satisfy a missing-figure check. To compare with the manuscript, use the same PDF filenames in its `figures/` directory. Font and TeX versions can change the PDF bytes.

## What each figure uses

| Figure | Source | Calculation |
|---|---|---|
| 1 | `circuits/fig1.tex` | Modular measurement and feedforward schematic |
| 2, 9 | `plots/fig02.py`, `plots/fig09.py` | Square and hexagonal qunaught sums with output loss |
| 3, 10 | `plots/fig03.py`, `plots/fig10.py` | Two Bell measurement protocols and, in Fig. 10, the two-qunaught beam splitter. Fig. 3 uses discrete 8 by 8 cells with an interpolated zero contour. |
| 4 | `plots/fig04.py` | GHZ generators for the product and entangled Gaussian inputs at 12 dB |
| 5 | `circuits/fig_bell_qubit_circuits.tex` | Two Bell circuit orders and the pulse sequence |
| 6 | `plots/fig06.py`, `plots/bell_check.py` | Replot 96 native generator records for 24 circuit settings. An independent grid calculation checks the inherited and complementary contrasts for both circuit orders. |
| 7 | `circuits/secVII_schematic.tex` | The four-cavity model and circuits |
| 8 | `plots/fig08.py` | Reconstruct collective homodyne densities from saved characteristic functions and noiseless marginal samples |
| 11 | `plots/fig11.py` | Recompute lossless Bell theory and plot 64 saved Monte Carlo estimates with pointwise intervals |
| 12 | `plots/fig12.py` | Propagate the qubit and oscillator on a Fourier grid for 104 settings using the supplied pulse strengths. Solve for the four balance points. |
| 13, 14 | `circuits/fig_ghz_protocols_review.tex`, `circuits/fig_ghz_measurements_review.tex` | Four GHZ protocols and six measurement circuits |

## Conventions and inputs

In `plots/comb.py`, the vacuum variance is 1/2, a width at squeezing s in dB is 10^(-s/20), and the loss transmissivity is the power transmission. The Gaussian comb is summed in momentum with lattice spacing √(2π). For the plotted generators the nonzero symplectic pairings have unit magnitude. The code evaluates the two ancilla factors at the displacement contracted by √τ before including the vacuum noise of the loss channel. The markers displaced horizontally in Fig. 2 use the same physical parameters as the model curves at zero loss.

* `bell_noiseless_native_values.csv` contains complex expectations, generator coefficients and dB values. The stored identifiers `eth` and `half` mean the beam splitter acts on the grid states and on the squeezed inputs, respectively.
* `bell_mc.csv` records 512 trajectories per setting. The plotted uncertainties use `pointwise_95_half_width_db`. The underlying trajectories are summarized in this file.
* `pulses.json` records the fixed single-mode pulse strengths, asymptotic overlap and equivalent ancilla squeezing. The Bell figure uses different pulse strengths.
* The `density_reduced_*.npz` files contain the four Fourier series in panel order. In `sum_route_curves.npz` columns 1, 2 and 4 are stored consecutively, with noiseless densities on their own grid and noisy characteristic functions. The third column uses `sum_route_s.npz`. The horizontal variable is the collective quadrature divided by √π. A projection of the sum of four positions does not determine the product of the four separately binned signs.

The optional simulation commands evaluate the selected pulse controls and resample the Bell trajectories. The archived figure inputs remain available for comparison. The optimization that selected the controls is outside this release.

## Checks and attribution

`plots/check_values.py` checks the single-mode differences at 20 dB, Bell identities, the GHZ grid, the equivalent ancilla values and the one-round pulse formula. Individual scripts also check the Bell pulse contrasts, density normalization, Monte Carlo grid and lossless theory. Run `reproduce.py` to execute all checks.

The pulse construction follows [Hastrup et al.](https://doi.org/10.1038/s41534-020-00353-3). The grid-state beam splitter order is described in [Fontboté-Schmidt et al.](https://arxiv.org/abs/2605.08009). The rendering scripts and diagrams have been adapted for this standalone package from the authors' figure sources. See LICENSE and NOTICE.
