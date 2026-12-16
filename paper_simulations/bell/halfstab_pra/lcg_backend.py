"""Small, explicit LCG boundary used by the PRA Bell/GHZ studies.

Public vectors in this package use ``qqpp`` ordering and ``hbar=1``.  The
``lcg_plus`` state data use interleaved ``qpqp`` ordering.  This module keeps
that conversion in one place and contains no manuscript-level model aliases.
"""

from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np
from scipy.special import log_ndtr, logsumexp
from thewalrus.symplectic import expand, rotation, xxpp_to_xpxp

from lcg_plus.base import State
from lcg_plus.operations.symplectic import expand_symplectic_matrix
from lcg_plus.states.coherent import outer_sqz_coherent

from .finite_energy import CombBasis, TruncatedGaussianComb


HBAR = 1.0


def _complex_sum_exp(log_terms: np.ndarray) -> complex:
    """Complex exponential sum with long-double accumulation."""

    terms = np.asarray(log_terms, dtype=np.clongdouble)
    reference = np.max(np.real(terms))
    scaled = np.exp(terms - reference)
    return complex(np.exp(np.longdouble(reference)) * np.sum(scaled, dtype=np.clongdouble))


def qqpp_to_qpqp(value: np.ndarray) -> np.ndarray:
    """Convert a vector or square matrix from ``qqpp`` to ``qpqp``."""

    arr = np.asarray(value)
    n = arr.shape[-1] // 2
    order = np.ravel(np.column_stack((np.arange(n), np.arange(n) + n)))
    if arr.ndim == 1:
        return arr[order]
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        return arr[np.ix_(order, order)]
    raise ValueError("expected a length-2n vector or a square 2n matrix")


def qpqp_to_qqpp(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    n = arr.shape[-1] // 2
    order = np.r_[np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]
    if arr.ndim == 1:
        return arr[order]
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        return arr[np.ix_(order, order)]
    raise ValueError("expected a length-2n vector or a square 2n matrix")


def normalize_state(state: State, *, label: str = "state") -> State:
    """Normalize signed/complex LCG decompositions without discarding phase."""

    state.get_norm()
    norm = complex(state.norm)
    if np.isfinite(norm.real) and abs(norm.imag) < 1e-10 and norm.real > 0.0:
        state.log_weights -= math.log(norm.real)
    elif np.isfinite(state.log_norm):
        state.log_weights -= state.log_norm
    else:
        raise RuntimeError(f"cannot normalize {label}: norm={norm!r}")
    state.weights = np.exp(state.log_weights)
    state.get_norm()
    if not (
        np.isfinite(state.means).all()
        and np.isfinite(state.covs).all()
        and np.isfinite(state.log_weights).all()
    ):
        raise RuntimeError(f"non-finite LCG data after normalizing {label}")
    return state


def data_tuple(state: State, *, copy: bool = False):
    if copy:
        return (
            state.means.copy(),
            state.covs.copy(),
            state.log_weights.copy(),
            int(state.num_k),
        )
    return state.means, state.covs, state.log_weights, int(state.num_k)


def state_from_data(data, *, num_modes: int | None = None, normalize: bool = True) -> State:
    if num_modes is None:
        num_modes = int(np.asarray(data[0]).shape[1] // 2)
    state = State(num_modes=num_modes, hbar=HBAR)
    state.update_data(
        (
            np.asarray(data[0]).copy(),
            np.asarray(data[1]).copy(),
            np.asarray(data[2]).copy(),
            int(data[3]),
        ),
        ordering="xpxp",
    )
    return normalize_state(state) if normalize else state


def copy_state(state: State, *, normalize: bool = False) -> State:
    return state_from_data(
        data_tuple(state, copy=True),
        num_modes=state.num_modes,
        normalize=normalize,
    )


def tensor_product(data_a, data_b):
    """Tensor two full LCG component banks in backend ``qpqp`` ordering."""

    means_a, covs_a, lw_a, k_a = data_a
    means_b, covs_b, lw_b, k_b = data_b
    means_a, means_b = np.asarray(means_a), np.asarray(means_b)
    covs_a, covs_b = np.asarray(covs_a), np.asarray(covs_b)
    lw_a, lw_b = np.asarray(lw_a), np.asarray(lw_b)
    if covs_a.ndim == 2:
        covs_a = covs_a[None, :, :]
    if covs_b.ndim == 2:
        covs_b = covs_b[None, :, :]
    n_a, n_b = len(means_a), len(means_b)
    d_a, d_b = means_a.shape[1], means_b.shape[1]
    means = np.concatenate(
        (np.repeat(means_a, n_b, axis=0), np.tile(means_b, (n_a, 1))),
        axis=1,
    )
    dtype = np.result_type(covs_a.dtype, covs_b.dtype)
    if len(covs_a) == 1 and len(covs_b) == 1:
        covs = np.zeros((1, d_a + d_b, d_a + d_b), dtype=dtype)
        covs[0, :d_a, :d_a] = covs_a[0]
        covs[0, d_a:, d_a:] = covs_b[0]
    else:
        full_a = np.repeat(covs_a, n_a, axis=0) if len(covs_a) == 1 else covs_a
        full_b = np.repeat(covs_b, n_b, axis=0) if len(covs_b) == 1 else covs_b
        covs = np.zeros((n_a * n_b, d_a + d_b, d_a + d_b), dtype=dtype)
        covs[:, :d_a, :d_a] = np.repeat(full_a, n_b, axis=0)
        covs[:, d_a:, d_a:] = np.tile(full_b, (n_a, 1, 1))
    return means, covs, (lw_a[:, None] + lw_b[None, :]).ravel(), int(k_a * k_b)


def cx_gate(*, gain: float, control: int, target: int, total_modes: int) -> np.ndarray:
    """Backend matrix for ``exp(-i gain q_control p_target / hbar)``."""

    local = np.eye(4)
    local[2, 0] = float(gain)
    local[1, 3] = -float(gain)
    return expand_symplectic_matrix(local, [control, target], total_modes)


def comb_state(comb: TruncatedGaussianComb) -> State:
    """Construct the normalized full ket/bra LCG density of a comb.

    No coefficient threshold is applied: numerical support is controlled only
    by ``comb.support``.  Thus cutoff and physical-model changes cannot be
    confused.
    """

    model = comb.model
    if not math.isclose(model.hbar, HBAR, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("the minimal PRA backend is pinned to hbar=1")
    delta = math.sqrt(model.peak_amplitude_width_sq / model.hbar)
    r_visible = -math.log(delta)
    r = r_visible if model.basis is CombBasis.Q else -r_visible
    centers = comb.centers()
    ideal = comb.ideal_centers()
    log_coeffs = -0.5 * model.envelope_amplitude_rate * ideal**2
    if model.basis is CombBasis.Q:
        gammas = centers / math.sqrt(2.0 * model.hbar)
    else:
        gammas = 1j * centers / math.sqrt(2.0 * model.hbar)
    alphas = np.exp(r) * gammas

    means: list[np.ndarray] = []
    log_weights: list[complex] = []
    covariance = None
    for i, alpha_i in enumerate(alphas):
        for j, alpha_j in enumerate(alphas):
            mean, cov, outer_log = outer_sqz_coherent(
                r,
                alpha_i,
                alpha_j,
                hbar=model.hbar,
            )
            means.append(np.asarray(mean))
            log_weights.append(complex(outer_log + log_coeffs[i] + log_coeffs[j]))
            if covariance is None:
                covariance = np.asarray(cov)
    data = (
        np.asarray(means),
        np.asarray(covariance)[None, :, :],
        np.asarray(log_weights, dtype=complex),
        len(log_weights),
    )
    return normalize_state(state_from_data(data, num_modes=1, normalize=False), label=model.family.value)


def linear_characteristic(state: State, beta_qqpp: np.ndarray) -> complex:
    """Return ``<exp(i beta^T x)>`` for a public ``qqpp`` vector."""

    beta = qqpp_to_qpqp(np.asarray(beta_qqpp, dtype=float))
    if beta.shape != (2 * state.num_modes,):
        raise ValueError("beta must have length 2*num_modes")
    if state.num_covs == 1:
        quadratic = np.full(
            state.num_weights,
            -0.5 * complex(beta @ state.covs[0] @ beta),
            dtype=complex,
        )
    else:
        quadratic = -0.5 * np.einsum("i,nij,j->n", beta, state.covs, beta)
    linear = 1j * (state.means @ beta)
    if state.num_k != state.num_weights:
        k = state.num_k
        conjugate_linear = 1j * (state.means.conjugate() @ beta)
        terms = np.concatenate(
            (
                state.log_weights[:k] + quadratic[:k] + linear[:k],
                state.log_weights[k:] + quadratic[k:] + linear[k:] - math.log(2.0),
                state.log_weights[k:].conjugate()
                + quadratic[k:]
                + conjugate_linear[k:]
                - math.log(2.0),
            )
        )
    else:
        terms = state.log_weights + quadratic + linear
    numerator = _complex_sum_exp(terms)
    if state.num_k == state.num_weights:
        denominator = _complex_sum_exp(state.log_weights)
    else:
        state.get_norm()
        denominator = complex(state.norm)
    return complex(numerator / denominator)


@contextmanager
def _temporary_seed(seed: int):
    previous = np.random.get_state()
    try:
        np.random.seed(int(seed) % (2**32 - 1))
        yield
    finally:
        np.random.set_state(previous)


def sample_homodyne(
    state: State,
    *,
    mode: int,
    angle: float,
    seed: int,
    rejection_method: str = "normal",
) -> tuple[float, int]:
    """Sample one physical homodyne outcome with LCG rejection sampling."""

    sample_state = state
    if not np.isclose(float(angle) % (2.0 * np.pi), 0.0):
        sample_state = copy_state(state, normalize=False)
        symplectic = xxpp_to_xpxp(
            expand(rotation(-float(angle)), mode, state.num_modes)
        )
        sample_state.apply_symplectic(symplectic)
    with _temporary_seed(seed):
        samples, rejects = sample_state.sample_dyne(
            [mode],
            shots=1,
            method=rejection_method,
        )
    return float(np.asarray(samples)[0, 0]), int(len(rejects))


def _homodyne_projection(state: State, *, mode: int, angle: float):
    """Return full-component ``(mu, variance, log_weight)`` for a quadrature."""

    if state.num_k != state.num_weights:
        raise ValueError("inverse-CDF production sampling requires a full component bank")
    iq, ip = 2 * int(mode), 2 * int(mode) + 1
    c, s = math.cos(float(angle)), math.sin(float(angle))
    mu = state.means[:, iq] * c + state.means[:, ip] * s
    if state.num_covs == 1:
        cov = state.covs[0]
        variance = np.full(
            state.num_weights,
            cov[iq, iq] * c**2 + 2.0 * cov[iq, ip] * c * s + cov[ip, ip] * s**2,
            dtype=complex,
        )
    else:
        covariance = state.covs
        variance = (
            covariance[:, iq, iq] * c**2
            + 2.0 * covariance[:, iq, ip] * c * s
            + covariance[:, ip, ip] * s**2
        )
    if np.any(np.abs(variance) == 0.0):
        raise RuntimeError("zero projected Gaussian variance")
    return np.asarray(mu, dtype=complex), np.asarray(variance, dtype=complex), np.asarray(state.log_weights)


class GaussianMixtureCDF:
    """Analytic CDF of a normalized full LCG quadrature marginal.

    Complex ket/bra Gaussian terms are retained through the summation.  No
    negative-density clipping or finite-grid renormalization is performed.
    """

    def __init__(self, state: State, *, mode: int, angle: float) -> None:
        self.mu, self.variance, log_weights = _homodyne_projection(
            state,
            mode=mode,
            angle=angle,
        )
        reference = float(np.max(np.real(log_weights)))
        self.log_weights = np.asarray(log_weights - reference, dtype=complex)
        self.log_total = complex(logsumexp(self.log_weights))
        self.total = complex(np.exp(self.log_total))
        scale = max(abs(self.total.real), 1.0)
        if not np.isfinite(self.total.real) or self.total.real <= 0.0:
            raise RuntimeError(f"non-positive marginal integral {self.total!r}")
        if abs(self.total.imag) > 2e-11 * scale:
            raise RuntimeError(f"marginal integral has imaginary residue {self.total!r}")
        self.sqrt_variance = np.sqrt(self.variance)

    def cdf_complex(self, x: float) -> complex:
        z = (float(x) - self.mu) / self.sqrt_variance
        log_terms = self.log_weights + log_ndtr(z)
        return complex(np.exp(logsumexp(log_terms) - self.log_total))

    def density_complex(self, x: float) -> complex:
        z = (float(x) - self.mu) / self.sqrt_variance
        log_terms = (
            self.log_weights
            - 0.5 * z**2
            - 0.5 * math.log(2.0 * math.pi)
            - np.log(self.sqrt_variance)
        )
        return complex(np.exp(logsumexp(log_terms) - self.log_total))

    def inverse(
        self,
        uniform: float,
        *,
        tail_tolerance: float = 1e-12,
        numerical_tolerance: float = 2e-10,
        x_tolerance: float = 2e-11,
        audit_points: int = 129,
        max_expansions: int = 12,
    ) -> tuple[float, dict[str, object]]:
        uniform = float(uniform)
        if not (0.0 < uniform < 1.0):
            raise ValueError("uniform must lie strictly between zero and one")
        real_centers = np.real(self.mu)
        scale = math.sqrt(float(np.max(np.abs(self.variance))))
        half_width = max(8.0 * math.sqrt(HBAR), float(np.max(np.abs(real_centers))) + 10.0 * scale)
        lower, upper = -half_width, half_width
        expansions = 0
        while True:
            f_lower = self.cdf_complex(lower)
            f_upper = self.cdf_complex(upper)
            if (
                f_lower.real <= tail_tolerance
                and 1.0 - f_upper.real <= tail_tolerance
                and abs(f_lower.imag) <= numerical_tolerance
                and abs(f_upper.imag) <= numerical_tolerance
            ):
                break
            expansions += 1
            if expansions > max_expansions:
                raise RuntimeError(
                    "failed to enclose the homodyne CDF tails: "
                    f"F(lo)={f_lower!r}, F(hi)={f_upper!r}"
                )
            lower *= 2.0
            upper *= 2.0

        audit_axis = np.linspace(lower, upper, int(audit_points))
        audit_cdf = np.asarray([self.cdf_complex(x) for x in audit_axis])
        audit_density = np.asarray([self.density_complex(x) for x in audit_axis])
        max_imag_cdf = float(np.max(np.abs(audit_cdf.imag)))
        max_imag_density = float(np.max(np.abs(audit_density.imag)))
        min_cdf_step = float(np.min(np.diff(audit_cdf.real)))
        min_density = float(np.min(audit_density.real))
        density_scale = max(float(np.max(np.abs(audit_density.real))), 1.0)
        if max_imag_cdf > numerical_tolerance:
            raise RuntimeError(f"homodyne CDF imaginary residue {max_imag_cdf:.3e}")
        if max_imag_density > numerical_tolerance * density_scale:
            raise RuntimeError(f"homodyne density imaginary residue {max_imag_density:.3e}")
        if min_cdf_step < -numerical_tolerance:
            raise RuntimeError(f"non-monotone homodyne CDF step {min_cdf_step:.3e}")
        if min_density < -numerical_tolerance * density_scale:
            raise RuntimeError(f"negative homodyne density {min_density:.3e}")

        lo, hi = lower, upper
        iterations = 0
        while hi - lo > x_tolerance and iterations < 100:
            mid = 0.5 * (lo + hi)
            value = self.cdf_complex(mid)
            if abs(value.imag) > numerical_tolerance:
                raise RuntimeError(f"inverse CDF imaginary residue {value.imag:.3e}")
            if value.real < uniform:
                lo = mid
            else:
                hi = mid
            iterations += 1
        sample = 0.5 * (lo + hi)
        f_sample = self.cdf_complex(sample)
        density_sample = self.density_complex(sample)
        diagnostics = {
            "sampler": "analytic-mixture-inverse-cdf-v1",
            "uniform": uniform,
            "bounds": [lower, upper],
            "tail_cdf": [f_lower.real, 1.0 - f_upper.real],
            "tail_imaginary": [f_lower.imag, f_upper.imag],
            "expansions": expansions,
            "audit_points": int(audit_points),
            "max_imaginary_cdf": max_imag_cdf,
            "max_imaginary_density": max_imag_density,
            "minimum_cdf_step": min_cdf_step,
            "minimum_density": min_density,
            "iterations": iterations,
            "cdf_at_sample": [f_sample.real, f_sample.imag],
            "density_at_sample": [density_sample.real, density_sample.imag],
        }
        return float(sample), diagnostics


def sample_homodyne_inverse_cdf(
    state: State,
    *,
    mode: int,
    angle: float,
    uniform: float,
) -> tuple[float, dict[str, object]]:
    """Sample one continuous homodyne result from the analytic mixture CDF."""

    return GaussianMixtureCDF(state, mode=mode, angle=angle).inverse(uniform)


def wrap_nearest(value: float, period: float) -> float:
    period = float(period)
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError("period must be positive and finite")
    return float(((float(value) + 0.5 * period) % period) - 0.5 * period)
