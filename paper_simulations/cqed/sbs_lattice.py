"""Section VII numerical routines: sbs lattice."""

import math
import numpy as np


def best_prereset_rotation(qubit_rho):
    """Bloch vector r of the ancilla before the reset (basis |g> = |0>, |e> = |1>): P(e) without rotation,
    the smallest P(e) any rotation reaches ((1 - |r|)/2) and the rotation angle that reaches it."""
    rho = np.asarray(qubit_rho)
    tr = np.real(np.trace(rho))
    rho = rho / tr
    rx = 2 * np.real(rho[0, 1])
    ry = -2 * np.imag(rho[0, 1])
    rz = np.real(rho[0, 0] - rho[1, 1])
    r = math.sqrt(rx * rx + ry * ry + rz * rz)
    angle = math.acos(max(-1.0, min(1.0, rz / r))) if r > 1e-15 else 0.0
    return dict(pe_no_rotation=float((1 - rz) / 2), pe_best=float((1 - r) / 2), angle=float(angle), bloch_length=r)
