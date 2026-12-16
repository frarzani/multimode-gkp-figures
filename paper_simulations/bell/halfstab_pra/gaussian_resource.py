"""Theorem-1 passive equal-squeezer Gaussian resources in public ``qqpp``.

The projector formula is the authority.  The passive matrix and its compact
mode-unitary representation are independently certified against it before a
covariance is returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np


HBAR = 1.0
DEFAULT_TOLERANCE = 1e-12


class ResourceAnsatz(str, Enum):
    """Finite-energy Gaussian resource choices retained by the simulations."""

    LEGACY_MTILDE = "legacy-mtilde"
    PASSIVE_EQUAL_SQUEEZER = "passive-equal-squeezer"


@dataclass(frozen=True)
class PassiveModeUnitary:
    """Complex mode unitary and its real ``qqpp`` symplectic representation."""

    unitary: np.ndarray
    symplectic_qqpp: np.ndarray
    unitarity_residual: float
    reconstruction_residual: float

    def to_dict(self) -> dict[str, object]:
        return {
            "unitary_real": self.unitary.real.tolist(),
            "unitary_imag": self.unitary.imag.tolist(),
            "symplectic_qqpp": self.symplectic_qqpp.tolist(),
            "unitarity_residual": self.unitarity_residual,
            "reconstruction_residual": self.reconstruction_residual,
        }


@dataclass(frozen=True)
class EqualSqueezerCertificate:
    """Machine-readable certificate for one inherited Lagrangian subspace."""

    hbar: float
    ordering: str
    tolerance: float
    num_modes: int
    rank: int
    beta_rows: np.ndarray
    basis: np.ndarray
    projector: np.ndarray
    passive_symplectic: np.ndarray
    passive_mode_unitary: PassiveModeUnitary
    delta: float
    input_covariance: np.ndarray
    covariance: np.ndarray
    transform_convention: str
    residuals: dict[str, float]
    inherited_characteristics: tuple[dict[str, object], ...]
    total_mean_photons: float
    input_squeezing_r: float

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "theorem1-equal-squeezer-certificate-v1",
            "hbar": self.hbar,
            "ordering": self.ordering,
            "tolerance": self.tolerance,
            "num_modes": self.num_modes,
            "rank": self.rank,
            "beta_rows": self.beta_rows.tolist(),
            "basis_columns": self.basis.tolist(),
            "projector": self.projector.tolist(),
            "passive_symplectic": self.passive_symplectic.tolist(),
            "passive_mode_unitary": self.passive_mode_unitary.to_dict(),
            "delta": self.delta,
            "input_covariance": self.input_covariance.tolist(),
            "covariance": self.covariance.tolist(),
            "transform_convention": self.transform_convention,
            "residuals": self.residuals,
            "inherited_characteristics": list(self.inherited_characteristics),
            "total_mean_photons": self.total_mean_photons,
            "input_squeezing_r": self.input_squeezing_r,
            "squeezers": self.num_modes,
            "squeezer_widths": [self.delta] * self.num_modes,
        }


def symplectic_form(num_modes: int) -> np.ndarray:
    if isinstance(num_modes, bool) or not isinstance(num_modes, int) or num_modes < 1:
        raise ValueError("num_modes must be a positive integer")
    zeros = np.zeros((num_modes, num_modes), dtype=float)
    return np.block([[zeros, np.eye(num_modes)], [-np.eye(num_modes), zeros]])


def _positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _validated_rows(
    beta_rows: Sequence[Sequence[float]] | np.ndarray,
    *,
    hbar: float,
    ordering: str,
    tolerance: float,
) -> tuple[np.ndarray, int, np.ndarray]:
    hbar = float(hbar)
    if hbar != HBAR:
        raise ValueError("Theorem-1 public resources are pinned to hbar=1")
    if ordering != "qqpp":
        raise ValueError("beta_rows must use the public qqpp ordering")
    tolerance = _positive_finite("tolerance", tolerance)
    rows = np.asarray(beta_rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] < 2 or rows.shape[1] % 2:
        raise ValueError("beta_rows must be a finite n-by-2n matrix")
    if not np.isfinite(rows).all():
        raise ValueError("beta_rows must contain only finite values")
    num_modes = rows.shape[1] // 2
    if rows.shape[0] != num_modes:
        raise ValueError("a Lagrangian basis must contain exactly n rows in 2n dimensions")
    rank = int(np.linalg.matrix_rank(rows, tol=tolerance))
    if rank != num_modes:
        raise ValueError(f"beta_rows are not full row rank: rank={rank}, expected={num_modes}")
    form = symplectic_form(num_modes)
    lagrangian_residual = float(np.max(np.abs(rows @ form @ rows.T)))
    if lagrangian_residual > tolerance:
        raise ValueError(
            f"beta_rows are not Lagrangian: residual={lagrangian_residual:.3e}"
        )
    return rows, num_modes, form


def lagrangian_projector(
    beta_rows: Sequence[Sequence[float]] | np.ndarray,
    *,
    hbar: float = HBAR,
    ordering: str = "qqpp",
    tolerance: float = DEFAULT_TOLERANCE,
) -> np.ndarray:
    rows, _, _ = _validated_rows(
        beta_rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    gram = rows @ rows.T
    projector = rows.T @ np.linalg.solve(gram, rows)
    projector = 0.5 * (projector + projector.T)
    residual = max(
        float(np.max(np.abs(projector @ projector - projector))),
        float(np.max(np.abs(projector @ rows.T - rows.T))),
    )
    if residual > tolerance:
        raise RuntimeError(f"projector certificate failed: residual={residual:.3e}")
    return projector


def lagrangian_basis(
    beta_rows: Sequence[Sequence[float]] | np.ndarray,
    *,
    hbar: float = HBAR,
    ordering: str = "qqpp",
    tolerance: float = DEFAULT_TOLERANCE,
) -> np.ndarray:
    """Return a deterministic sign-fixed orthonormal basis as matrix columns."""

    rows, num_modes, _ = _validated_rows(
        beta_rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    basis, triangular = np.linalg.qr(rows.T, mode="reduced")
    if basis.shape != (2 * num_modes, num_modes) or np.min(np.abs(np.diag(triangular))) <= tolerance:
        raise RuntimeError("deterministic QR failed to resolve the Lagrangian basis")
    for column in range(num_modes):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0.0:
            basis[:, column] *= -1.0
    return basis


def passive_equal_squeezer_symplectic(
    beta_rows: Sequence[Sequence[float]] | np.ndarray,
    *,
    hbar: float = HBAR,
    ordering: str = "qqpp",
    tolerance: float = DEFAULT_TOLERANCE,
) -> np.ndarray:
    rows, num_modes, form = _validated_rows(
        beta_rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    basis = lagrangian_basis(
        rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    passive = np.column_stack((form @ basis, basis)).T
    orthogonal_residual = float(np.max(np.abs(passive @ passive.T - np.eye(2 * num_modes))))
    symplectic_residual = float(np.max(np.abs(passive @ form @ passive.T - form)))
    if orthogonal_residual > tolerance:
        raise RuntimeError(f"passive matrix is not orthogonal: residual={orthogonal_residual:.3e}")
    if symplectic_residual > tolerance:
        raise RuntimeError(f"passive matrix is not symplectic: residual={symplectic_residual:.3e}")
    return passive


def passive_mode_unitary(
    passive_qqpp: np.ndarray,
    *,
    hbar: float = HBAR,
    ordering: str = "qqpp",
    tolerance: float = DEFAULT_TOLERANCE,
) -> PassiveModeUnitary:
    if float(hbar) != HBAR:
        raise ValueError("passive mode unitary is pinned to hbar=1")
    if ordering != "qqpp":
        raise ValueError("passive symplectic matrix must use qqpp ordering")
    tolerance = _positive_finite("tolerance", tolerance)
    passive = np.asarray(passive_qqpp, dtype=float)
    if passive.ndim != 2 or passive.shape[0] != passive.shape[1] or passive.shape[0] % 2:
        raise ValueError("passive_qqpp must be a square 2n-by-2n matrix")
    num_modes = len(passive) // 2
    form = symplectic_form(num_modes)
    orthogonal_residual = float(np.max(np.abs(passive @ passive.T - np.eye(2 * num_modes))))
    symplectic_residual = float(np.max(np.abs(passive @ form @ passive.T - form)))
    if max(orthogonal_residual, symplectic_residual) > tolerance:
        raise ValueError("passive_qqpp is not orthogonal-symplectic")
    x = passive[:num_modes, :num_modes]
    y = passive[num_modes:, :num_modes]
    unitary = x + 1j * y
    reconstructed = np.block([[unitary.real, -unitary.imag], [unitary.imag, unitary.real]])
    unitary_residual = float(np.max(np.abs(unitary.conj().T @ unitary - np.eye(num_modes))))
    reconstruction_residual = float(np.max(np.abs(reconstructed - passive)))
    if max(unitary_residual, reconstruction_residual) > tolerance:
        raise RuntimeError("complex passive-unitary representation failed certification")
    return PassiveModeUnitary(
        unitary=unitary,
        symplectic_qqpp=passive.copy(),
        unitarity_residual=unitary_residual,
        reconstruction_residual=reconstruction_residual,
    )


def gaussian_characteristic(beta_qqpp: np.ndarray, covariance_qqpp: np.ndarray) -> float:
    beta = np.asarray(beta_qqpp, dtype=float)
    covariance = np.asarray(covariance_qqpp, dtype=float)
    if beta.ndim != 1 or covariance.shape != (len(beta), len(beta)):
        raise ValueError("beta and covariance dimensions disagree")
    return float(math.exp(-0.5 * float(beta @ covariance @ beta)))


def equal_squeezer_certificate(
    beta_rows: Sequence[Sequence[float]] | np.ndarray,
    delta: float,
    *,
    hbar: float = HBAR,
    ordering: str = "qqpp",
    tolerance: float = DEFAULT_TOLERANCE,
) -> EqualSqueezerCertificate:
    rows, num_modes, form = _validated_rows(
        beta_rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    delta = _positive_finite("delta", delta)
    projector = lagrangian_projector(
        rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    basis = lagrangian_basis(rows, hbar=hbar, ordering=ordering, tolerance=tolerance)
    passive = passive_equal_squeezer_symplectic(
        rows, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    mode_unitary = passive_mode_unitary(
        passive, hbar=hbar, ordering=ordering, tolerance=tolerance
    )
    identity = np.eye(2 * num_modes)
    covariance = 0.5 * delta**2 * projector + 0.5 / delta**2 * (identity - projector)
    input_covariance = np.diag(
        [0.5 / delta**2] * num_modes + [0.5 * delta**2] * num_modes
    )
    transformed_ot = passive.T @ input_covariance @ passive
    transformed_o = passive @ input_covariance @ passive.T
    correct_residual = float(np.max(np.abs(transformed_ot - covariance)))
    opposite_residual = float(np.max(np.abs(transformed_o - covariance)))
    if correct_residual > tolerance:
        raise RuntimeError(f"O.T @ Sigma_in @ O disagrees with projector: {correct_residual:.3e}")
    purity_residual = float(np.max(np.abs(covariance @ form @ covariance - 0.25 * form)))
    if purity_residual > tolerance:
        raise RuntimeError(f"equal-squeezer covariance is not pure: residual={purity_residual:.3e}")
    inherited = []
    characteristic_residual = 0.0
    for beta in rows:
        observed = gaussian_characteristic(beta, covariance)
        expected = float(math.exp(-0.25 * float(beta @ beta) * delta**2))
        characteristic_residual = max(characteristic_residual, abs(observed - expected))
        inherited.append(
            {
                "beta_qqpp": beta.tolist(),
                "norm2": float(beta @ beta),
                "covariance_variance": float(beta @ covariance @ beta),
                "characteristic": observed,
                "theorem_characteristic": expected,
                "absolute_error": abs(observed - expected),
            }
        )
    if characteristic_residual > tolerance:
        raise RuntimeError(
            f"inherited characteristic certificate failed: residual={characteristic_residual:.3e}"
        )
    residuals = {
        "basis_orthonormality": float(np.max(np.abs(basis.T @ basis - np.eye(num_modes)))),
        "basis_lagrangian": float(np.max(np.abs(basis.T @ form @ basis))),
        "row_lagrangian": float(np.max(np.abs(rows @ form @ rows.T))),
        "projector_idempotence": float(np.max(np.abs(projector @ projector - projector))),
        "passive_orthogonality": float(np.max(np.abs(passive @ passive.T - identity))),
        "passive_symplecticity": float(np.max(np.abs(passive @ form @ passive.T - form))),
        "projector_covariance_agreement": correct_residual,
        "opposite_transpose_covariance_disagreement": opposite_residual,
        "purity": purity_residual,
        "inherited_characteristic": characteristic_residual,
    }
    maximum_required = max(value for key, value in residuals.items() if key != "opposite_transpose_covariance_disagreement")
    if maximum_required > tolerance:
        raise RuntimeError(f"equal-squeezer certificate failed: residual={maximum_required:.3e}")
    input_r = -math.log(delta)
    return EqualSqueezerCertificate(
        hbar=float(hbar),
        ordering=ordering,
        tolerance=float(tolerance),
        num_modes=num_modes,
        rank=num_modes,
        beta_rows=rows.copy(),
        basis=basis,
        projector=projector,
        passive_symplectic=passive,
        passive_mode_unitary=mode_unitary,
        delta=delta,
        input_covariance=input_covariance,
        covariance=covariance,
        transform_convention="Sigma_eq = O.T @ Sigma_in @ O",
        residuals=residuals,
        inherited_characteristics=tuple(inherited),
        total_mean_photons=float((np.trace(covariance) - num_modes) / 2.0),
        input_squeezing_r=input_r,
    )


def passive_equal_squeezer_covariance(
    beta_rows: Sequence[Sequence[float]] | np.ndarray,
    delta: float,
    *,
    hbar: float = HBAR,
    ordering: str = "qqpp",
    tolerance: float = DEFAULT_TOLERANCE,
) -> np.ndarray:
    return equal_squeezer_certificate(
        beta_rows, delta, hbar=hbar, ordering=ordering, tolerance=tolerance
    ).covariance.copy()
