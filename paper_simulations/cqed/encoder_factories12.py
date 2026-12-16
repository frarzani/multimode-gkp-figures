"""Section VII numerical routines: encoder factories12."""

import numpy as np
from scipy.fft import fft, ifft
from common12 import L
SEED_RMAX = 15 / (20 / np.log(10))         # 1.7269
FORCE_CAP = 2.24


class Factory:
    """Arbitrary local R(theta, phi), CD(d, k); squeezed seed and final position offset.  Output: (2, N) unit
    vector (transmon record x grid).  Uses a uniform grid."""

    def __init__(self, x, depth):
        self.x, self.depth = x, depth
        self.h = x[1] - x[0]
        self.omega = 2 * np.pi * np.fft.fftfreq(len(x), d=self.h)
        self.bounds = [(0, SEED_RMAX), (-2 * L, 2 * L)] + [(-2 * np.pi, 2 * np.pi), (-2 * np.pi, 2 * np.pi),
                                                         (-FORCE_CAP, FORCE_CAP), (-FORCE_CAP, FORCE_CAP)] * depth
        self.npar = 2 + 4 * depth

    def propagate(self, params):
        x, omega = self.x, self.omega
        r, off = params[:2]
        width = np.exp(-r)
        seed = np.sqrt(self.h / (np.sqrt(np.pi) * width)) * np.exp(-x * x / (2 * width * width))
        psi = np.stack([seed, 0 * seed]).astype(complex)
        states, tape = [psi], []
        s = np.array([1., -1.])[:, None]
        for theta, phi, d, k in np.asarray(params[2:]).reshape(-1, 4):
            axis = np.array([[0, np.exp(-1j * phi)], [np.exp(1j * phi), 0]])
            daxis = np.array([[0, -1j * axis[0, 1]], [1j * axis[1, 0], 0]])
            unit = np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * axis
            phase = np.exp(1j * (s * k * x - k * d / 2))
            trans = np.exp(-1j * s * d * omega)
            moved = fft(unit @ psi, axis=-1) * trans
            out = phase * ifft(moved, axis=-1)
            d_d = phase * ifft(-1j * s * omega * moved, axis=-1) - .5j * k * out
            d_k = 1j * (s * x - d / 2) * out
            tape.append((unit, -.5j * axis @ unit @ psi, -1j * np.sin(theta / 2) * daxis @ psi, phase, trans, d_d, d_k))
            psi = out
            states.append(psi)
        off_phase = np.exp(-1j * off * omega)
        ft = fft(psi, axis=-1) * off_phase
        final = ifft(ft, axis=-1)
        self._cache = dict(params=np.array(params), tape=tape, seed=seed, width=width, ft=ft, off_phase=off_phase)
        return final, states
