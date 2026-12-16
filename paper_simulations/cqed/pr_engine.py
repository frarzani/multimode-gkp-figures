"""Section VII numerical routines: pr engine."""

import numpy as np
from common12 import comb
SQ = np.sqrt(np.pi)
EPS10 = float(np.arctanh(0.1))
PTS, HALF = 16, 16                    # the coherent-factory grid of the SUM route (encoder_factories12_run)


def grid(pts=PTS, half=HALF):
    n = int(round(half * pts))
    return np.arange(-n, n + 1) * (SQ / pts)


class Target:
    def __init__(self, x, eps=EPS10, nmodes=4):
        self.x, self.eps, self.n = x, eps, nmodes
        self.h = x[1] - x[0]
        f = comb(x, eps)
        self.g = np.stack([f[0] + f[1], f[0] - f[1]])          # damped |+> and |-> combs (real)
        G = self.g @ self.g.T * self.h
        self.n00, self.n01, self.n11 = G[0, 0], G[0, 1], G[1, 1]
        self.Nt = self.n00 ** nmodes + 2 * self.n01 ** nmodes + self.n11 ** nmodes
        self.omega = 2 * np.pi * np.fft.fftfreq(len(x), d=self.h)

    def plus(self):
        """Normalized single-mode damped |+> (function values)."""
        return self.g[0] / np.sqrt(self.n00)
