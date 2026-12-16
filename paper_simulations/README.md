# Simulations for the multimode GKP paper

This directory contains the trajectory and circuit simulations behind Figs. 8 and 11 and Table II. The [figure repository](https://github.com/hanoipho997/multimode-gkp-figures) also contains the analytical calculations, pulse checks, drawings and plotting scripts for all 14 figures. Its default build uses archived data for these two expensive simulations.

Run the commands below from the repository root. The test environment used CPython 3.13.12. The cQED calculations require only NumPy and SciPy. The full requirements include the Bell dependencies. Keep Python assertions enabled.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r paper_simulations/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python paper_simulations/check.py
```

The check verifies file digests, compares the six archived figure inputs with the plotting data when present, and calculates the Section VII ratios from the archived intervals and uncertainties. The runners write to `runs/` by default. Use `--out` for a separate output directory. Keep the references unchanged.

## Fig. 11 — Bell Monte Carlo

```sh
python paper_simulations/bell/replay.py --cell 6 6
# Full grid, 32,768 trajectories
python paper_simulations/bell/replay.py --all
```

The two arguments are Gaussian input and sensor squeezing in dB. The grid runs from 6 to 20 dB in steps of 2 dB. Each cell samples 512 trajectories in blocks of 64 using the inverse CDF and master seed 20260904. The input grid and sampling rules are in `bell/protocol.json`, whose historical figure number predates the appendix numbering. The runner reads the selected comb cutoff for each setting from `reference/bell_mc.csv`. It evaluates the complex expectations, checks the statistical acceptance criteria, and compares the effective squeezing and pointwise 95% half-widths with the archive to absolute tolerance 1e-7 dB. The complete grid writes `runs/bell/bell_mc.csv`.

The first cell should give 2.93134984 dB. Repeating a command can reuse completed blocks with matching settings and code. Choose a new output directory for an independent run with the same seeds. The Bell implementation is in `bell/halfstab_pra/`. The required unmodified [lcg_plus](https://github.com/qpit/lcg_plus) modules are included under `bell/vendor/` with the upstream license.

## Fig. 8 and Table II — four-cavity preparation

The controls in `cqed/controls/` specify the 26 echoed conditional displacements of the reduced protocol and the selected local factories and cavity order for each SUM circuit. Nord and Yale label parameter sets of the effective noise model in `cqed/tier1_params.py`. The commands evaluate these fixed controls. Repeating the optimization of the controls is outside this package.

### Shorter calculations

```sh
python paper_simulations/cqed/target.py
python paper_simulations/cqed/replay.py ideal
python paper_simulations/cqed/replay.py sum-ideal
python paper_simulations/cqed/replay.py sum-curves
python paper_simulations/cqed/replay.py order0
python paper_simulations/cqed/check_histories.py
python paper_simulations/cqed/replay.py sum-smoke --device Nord
```

* `target.py` evaluates the product-input SUM fidelity bound (0.444520) and the binned fidelity of the damped target (0.9994) on two independent grids.
* `ideal` evaluates the noiseless reduced circuit in momentum space, checks F and F4 and regenerates its Fig. 8 characteristic functions. `sum-ideal` checks the noiseless SUM fidelities.
* `sum-curves` evolves the local preparations, applies the Gaussian SUM channel and reconstructs the noisy and noiseless curves for both devices. Column three uses the sum of all four positions. Its homodyne density and the product of the four binned signs are distinct observables.
* `order0` keeps the event-free history at the paper cutoffs. The history check compares the table and figure implementations for that history and selected histories with one and multiple events. `sum-smoke` exercises both SUM contractions with a single Sobol point. These diagnostics do not estimate the full noisy results.

### Full noisy calculations

These can require many CPU hours and substantial memory. The default runs one process and both devices. Use `--device Nord` or `--device Yale` to select one. The reduced calculations support `--workers N` on Linux with fork. Keep the numerical libraries single-threaded when using multiple workers.

```sh
python paper_simulations/cqed/replay.py reduced-curves
python paper_simulations/cqed/replay.py reduced-table
python paper_simulations/cqed/replay.py sum-table
```

The reduced protocol uses Fock cutoffs 140, 120 and 180 for the single-mode, pivot and label calculations, respectively. It uses 4 and 2 quadrature nodes and 100 higher-order samples with seed 1. The SUM calculation uses cutoff 120, prepares the seeds first and uses scrambled Sobol blocks with seed 4242 (6 × 128 for F and 4 × 256 for F4). The SUM integration can vary with the numerical library's eigenvectors in degenerate subspaces.

The figure commands compare every regenerated array against `reference/*.npz` with absolute tolerance 1e-8 before writing the corresponding file. The table commands save JSON and report differences from `reference/cqed.json` in units of the archived numerical uncertainty u. The two endpoints account for omitted probability weight. The uncertainty u is a separate numerical estimate. The check uses the archived convergence estimates and includes the SUM truncation deficit in the upper endpoint used for the ratios. The full commands evaluate the selected settings without repeating the separate cutoff and sampling convergence studies.
