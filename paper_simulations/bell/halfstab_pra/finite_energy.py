"""Explicit finite-energy qunaught model specifications.

The specification is ket-level.  For integer ``k`` it defines an unnormalised
component amplitude

    c_k = exp[-rate * (k * ideal_spacing)**2 / 2]

and a minimum-uncertainty Gaussian tooth centered at

    center_scale * k * ideal_spacing.

``peak_amplitude_width_sq`` is the denominator width in a wavefunction
``exp[-(x-center)**2 / (2 * peak_amplitude_width_sq)]``.  Consequently the
probability variance of a tooth is exactly half that value.  Naming both
quantities prevents the factor-of-two ambiguity present in the draft notes.

This module deliberately does not convert ket amplitudes directly into LCG
density weights.  The separate ``lcg_backend`` boundary performs the full
ket/bra conversion, including overlap phases, without pair pruning.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np


class CombBasis(str, Enum):
    """Quadrature containing the visible comb peaks."""

    Q = "q"
    P = "p"


class FiniteEnergyFamily(str, Enum):
    """Non-interchangeable finite-energy state families."""

    FIXED_LATTICE_GAUSSIAN_ENVELOPE = "fixed-lattice-gaussian-envelope-v1"
    EXACT_FOCK_DAMPED = "exact-fock-damped-v1"


@dataclass(frozen=True)
class IntegerSupport:
    """Symmetric finite truncation ``k in {-kmax, ..., kmax}``."""

    kmax: int

    def __post_init__(self) -> None:
        if isinstance(self.kmax, bool) or not isinstance(self.kmax, int):
            raise TypeError("kmax must be an integer")
        if self.kmax < 0:
            raise ValueError("kmax must be non-negative")

    def indices(self) -> np.ndarray:
        return np.arange(-self.kmax, self.kmax + 1, dtype=int)


def _positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


@dataclass(frozen=True)
class GaussianCombSpec:
    """Unambiguous Gaussian-envelope displaced-squeezed qunaught contract.

    The envelope is evaluated on the *ideal pre-contraction lattice*.  This is
    immaterial for the fixed-lattice family but essential for the exact
    Fock-damped mapping.  ``source_parameter`` and ``source_value`` retain the
    original primary-parameter interface; ``source_parameters`` is the
    complete named parameterization serialized by :meth:`to_dict`.
    """

    family: FiniteEnergyFamily
    basis: CombBasis
    hbar: float
    ideal_spacing: float
    center_scale: float
    peak_amplitude_width_sq: float
    envelope_amplitude_rate: float
    source_parameter: str
    source_value: float
    source_parameters: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", FiniteEnergyFamily(self.family))
        object.__setattr__(self, "basis", CombBasis(self.basis))
        for name in (
            "hbar",
            "ideal_spacing",
            "center_scale",
            "peak_amplitude_width_sq",
        ):
            object.__setattr__(self, name, _positive_finite(name, getattr(self, name)))
        rate = float(self.envelope_amplitude_rate)
        if not math.isfinite(rate) or rate < 0.0:
            raise ValueError("envelope_amplitude_rate must be finite and non-negative")
        object.__setattr__(self, "envelope_amplitude_rate", rate)
        object.__setattr__(
            self,
            "source_value",
            _positive_finite("source_value", self.source_value),
        )
        if not self.source_parameter:
            raise ValueError("source_parameter must be non-empty")
        source_parameters = tuple(self.source_parameters)
        if not source_parameters:
            source_parameters = ((self.source_parameter, self.source_value),)
        normalized_parameters: list[tuple[str, float]] = []
        names: set[str] = set()
        for item in source_parameters:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "source_parameters entries must be (name, value) tuples"
                )
            name, value = item
            if not isinstance(name, str) or not name:
                raise ValueError("source parameter names must be non-empty strings")
            if name in names:
                raise ValueError(f"duplicate source parameter {name!r}")
            names.add(name)
            normalized_parameters.append(
                (name, _positive_finite(f"source_parameters[{name!r}]", value))
            )
        if self.source_parameter not in names:
            raise ValueError(
                "source_parameter must name an entry in source_parameters"
            )
        parameter_values = dict(normalized_parameters)
        if parameter_values[self.source_parameter] != self.source_value:
            raise ValueError(
                "source_value must equal the entry named by source_parameter"
            )
        object.__setattr__(self, "source_parameters", tuple(normalized_parameters))

    @property
    def physical_spacing(self) -> float:
        return self.center_scale * self.ideal_spacing

    @property
    def peak_probability_variance(self) -> float:
        return 0.5 * self.peak_amplitude_width_sq

    @property
    def conjugate_probability_variance(self) -> float:
        return self.hbar**2 / (4.0 * self.peak_probability_variance)

    def covariance_qp(self) -> np.ndarray:
        """Pure-tooth quadrature covariance in ``(q, p)`` ordering."""

        visible = self.peak_probability_variance
        conjugate = self.conjugate_probability_variance
        if self.basis is CombBasis.Q:
            return np.diag([visible, conjugate])
        return np.diag([conjugate, visible])

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family.value,
            "basis": self.basis.value,
            "hbar": self.hbar,
            "ideal_spacing": self.ideal_spacing,
            "center_scale": self.center_scale,
            "physical_spacing": self.physical_spacing,
            "peak_amplitude_width_sq": self.peak_amplitude_width_sq,
            "peak_probability_variance": self.peak_probability_variance,
            "conjugate_probability_variance": self.conjugate_probability_variance,
            "envelope_amplitude_rate": self.envelope_amplitude_rate,
            "source_parameter": self.source_parameter,
            "source_value": self.source_value,
            "source_parameters": dict(self.source_parameters),
            "normalisation": "infinite-ket-state-requires-normalisation",
        }


@dataclass(frozen=True)
class TruncatedGaussianComb:
    """A numerical support choice applied to a physical model specification."""

    model: GaussianCombSpec
    support: IntegerSupport

    def __post_init__(self) -> None:
        if not isinstance(self.model, GaussianCombSpec):
            raise TypeError("model must be GaussianCombSpec")
        if not isinstance(self.support, IntegerSupport):
            raise TypeError("support must be IntegerSupport")

    def indices(self) -> np.ndarray:
        return self.support.indices()

    def ideal_centers(self) -> np.ndarray:
        return self.model.ideal_spacing * self.indices().astype(float)

    def centers(self) -> np.ndarray:
        return self.model.center_scale * self.ideal_centers()

    def amplitude_coefficients(self) -> np.ndarray:
        ideal = self.ideal_centers()
        return np.exp(-0.5 * self.model.envelope_amplitude_rate * ideal**2)

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model.to_dict(),
            "numerical_truncation": {
                "kind": "symmetric-integer-support",
                "kmax": self.support.kmax,
                "indices": self.indices().tolist(),
            },
            "ideal_centers": self.ideal_centers().tolist(),
            "centers": self.centers().tolist(),
            "amplitude_coefficients": self.amplitude_coefficients().tolist(),
            "normalisation": "not-applied-ket-amplitudes-only",
        }


def fixed_lattice_qunaught(
    *,
    delta_s: float,
    kappa_s: float,
    basis: CombBasis | str,
    hbar: float = 1.0,
) -> GaussianCombSpec:
    """Maxime's fixed-lattice sensor ansatz with BOTH parameters free.

    Note ``-8`` lines 2860-2884 carries an independent tooth width ``delta_s``
    and envelope rate ``kappa_s``:

        sum_k exp(-pi * kappa_s**2 * k**2)
              exp(-(x-sqrt(2*pi)*k)**2 / (2*delta_s**2)).

    Section 11 collapses these to ``kappa_s = delta_s``, which is what
    :func:`maxime_fixed_lattice_qunaught` builds.  Freeing ``kappa_s`` can
    balance the visible and conjugate *first-harmonic* characteristic values
    at a specified numerical support; it does not make the finite-width,
    fixed-lattice state an exact Fourier eigenstate or identify it with the
    number-damped comb.  Higher harmonics and non-axial probes can retain a
    difference.  See
    ``halfstab_pra.effective_squeezing.first_harmonic_balancing_kappa_s``.

    Both parameters are wavefunction-amplitude quantities, not probability
    standard deviations.
    """

    delta_s = _positive_finite("delta_s", delta_s)
    kappa_s = _positive_finite("kappa_s", kappa_s)
    hbar = _positive_finite("hbar", hbar)
    return GaussianCombSpec(
        family=FiniteEnergyFamily.FIXED_LATTICE_GAUSSIAN_ENVELOPE,
        basis=CombBasis(basis),
        hbar=hbar,
        ideal_spacing=math.sqrt(2.0 * math.pi * hbar),
        center_scale=1.0,
        peak_amplitude_width_sq=hbar * delta_s**2,
        envelope_amplitude_rate=kappa_s**2 / hbar,
        source_parameter="delta_s",
        source_value=delta_s,
        source_parameters=(("delta_s", delta_s), ("kappa_s", kappa_s)),
    )


def maxime_fixed_lattice_qunaught(
    *,
    delta_s: float,
    basis: CombBasis | str,
    hbar: float = 1.0,
) -> GaussianCombSpec:
    """Section 11's symmetric fixed-lattice sensor, i.e. ``kappa_s = delta_s``.

    This is the manuscript's claim-bearing model.  It is the ``kappa_s ==
    delta_s`` slice of :func:`fixed_lattice_qunaught`.
    """

    return fixed_lattice_qunaught(
        delta_s=delta_s,
        kappa_s=delta_s,
        basis=basis,
        hbar=hbar,
    )


def fock_damped_qunaught(
    *,
    epsilon: float,
    basis: CombBasis | str,
    hbar: float = 1.0,
) -> GaussianCombSpec:
    """Exact ket-level ``exp(-epsilon*n)`` qunaught parameter mapping.

    This factory is retained as an explicitly different robustness model.  It
    must never be silently substituted for the fixed-lattice manuscript
    sensor.
    """

    epsilon = _positive_finite("epsilon", epsilon)
    hbar = _positive_finite("hbar", hbar)
    tangent = math.tanh(epsilon)
    return GaussianCombSpec(
        family=FiniteEnergyFamily.EXACT_FOCK_DAMPED,
        basis=CombBasis(basis),
        hbar=hbar,
        ideal_spacing=math.sqrt(2.0 * math.pi * hbar),
        center_scale=1.0 / math.cosh(epsilon),
        peak_amplitude_width_sq=hbar * tangent,
        envelope_amplitude_rate=tangent / hbar,
        source_parameter="epsilon",
        source_value=epsilon,
        source_parameters=(("epsilon", epsilon),),
    )


def delta_s_from_db(sensor_db: float) -> float:
    """Return ``Delta_S`` from ``-10 log10(Delta_S**2)``.

    This is the parameter axis used by Maxime's fixed-comb formulas.  It is
    deliberately *not* called an achieved output squeezing: the circuit gain
    and finite-resource back-action determine the latter.
    """

    sensor_db = float(sensor_db)
    if not math.isfinite(sensor_db):
        raise ValueError("sensor_db must be finite")
    return 10.0 ** (-sensor_db / 20.0)


def matched_fock_damped_qunaught(
    *,
    delta_s: float,
    basis: CombBasis | str,
    hbar: float = 1.0,
) -> GaussianCombSpec:
    """Exact Fock-damped comparator matched to a fixed-comb tooth width.

    The match is ``tanh(epsilon) = Delta_S**2``.  It makes the tooth
    covariance and ideal-lattice envelope coefficient identical between the
    two families.  The exact-Fock centers remain contracted by
    ``sech(epsilon) = sqrt(1-Delta_S**4)`` and therefore the states are not
    identified at finite energy.
    """

    delta_s = _positive_finite("delta_s", delta_s)
    if delta_s >= 1.0:
        raise ValueError("matched Fock damping requires 0 < delta_s < 1")
    return fock_damped_qunaught(
        epsilon=math.atanh(delta_s**2),
        basis=basis,
        hbar=hbar,
    )
