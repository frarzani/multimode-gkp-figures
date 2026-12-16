"""Section VII numerical routines: engine A."""

import numpy as np
from fockops import L, comb_parts, momentum_grid_matrix, position_grid_matrix
from circuits import SQ_RATE
OMEGA_R = 0.088 * np.pi


def encoder_segments():
    """Bright compilation as (duration, generator G) pieces in ordinary coords (q0..q3,p0..p3)."""
    segs = []

    def rot(i, j, a):
        G = np.zeros((8, 8))
        w = np.sign(a) * OMEGA_R
        for (u, v) in ((i, j), (i + 4, j + 4)):
            G[u, v] = -w
            G[v, u] = w
        segs.append((abs(a) / OMEGA_R, G))

    def sq(m, s):
        G = np.zeros((8, 8))
        G[m, m] = np.sign(s) * SQ_RATE
        G[m + 4, m + 4] = -np.sign(s) * SQ_RATE
        segs.append((abs(s) / SQ_RATE, G))

    def shear(i, j, g):
        r = np.arcsinh(g / 2)
        a = 0.5 * np.arctan2(2, g)
        rot(i, j, -a)
        sq(i, r)
        sq(j, -r)
        rot(i, j, np.pi / 2 - a)

    rot(1, 2, -np.pi / 4)
    rot(1, 3, -np.arctan(1 / np.sqrt(2)))
    shear(1, 0, np.sqrt(3))
    rot(1, 3, np.arctan(1 / np.sqrt(2)))
    rot(1, 2, np.pi / 4)
    return segs


class Contractor:
    """Grid contraction of Tr[U^dag (x)X_j U (x)rho_j] in mixed coordinates (p0 | q1 q2 q3)."""

    def __init__(self, Nh, Nl, half=13.0, h=0.05, c=1.0, eps=0.2):
        self.p = np.arange(-half, half + h / 2, h)
        self.q = self.p.copy()
        self.h = h
        self.Phip = momentum_grid_matrix(self.p, Nh)        # <p|m> sqrt(h)
        self.Phiq = position_grid_matrix(self.q, Nl)
        self.E = np.exp(1j * np.outer(self.p, self.q))      # e^{i p q}
        self.c = c
        self.eps = eps
        self._build_targets()

    def _rescaled_dyad(self, x, fu, fv):
        """Matrix (grid basis) of Theta_c^*(|u><v|) for u,v given as callables of x."""
        c = self.c
        X = 0.5 * (x[:, None] + x[None, :])
        s = x[:, None] - x[None, :]
        return (fu(c * X + s / (2 * c)) * np.conj(fv(c * X - s / (2 * c)))) / c * self.h

    def _build_targets(self):
        def part(a, b, kind):
            def f(z):
                fz = comb_parts(z.ravel(), self.eps).reshape(2, *z.shape)
                if kind == 'hub':
                    return fz[a]
                return fz[0] + (1 - 2 * a) * fz[1]
            return f
        self.Th = {}
        self.Tl = {}
        for a in range(2):
            for b in range(2):
                self.Th[(a, b)] = self._rescaled_dyad(self.p, part(b, 0, 'hub'), part(a, 0, 'hub'))
                self.Tl[(a, b)] = self._rescaled_dyad(self.q, part(b, 0, 'leaf'), part(a, 0, 'leaf'))
        # normalization of the (unrescaled) target
        f = comb_parts(self.p, self.eps)
        g = np.stack([f[0] + f[1], f[0] - f[1]])
        self.norm = sum((f[a] @ f[b] * self.h) * (g[a] @ g[b] * self.h) ** 3 for a in range(2) for b in range(2))
        # decoders: sgn cos(c L p) and sgn cos(c L q)
        n = len(self.q)
        k = 2 * np.pi * np.fft.fftfreq(n, d=self.h)
        Fm = np.fft.fft(np.eye(n), axis=0) / np.sqrt(n)
        sc = lambda z: np.sign(np.cos(self.c * L * z))
        shift = np.exp(-1j * k * self.q[0])  # phase so that grid x starts at q[0]: unitary anyway
        self.Xl = Fm.conj().T @ np.diag(sc(k)) @ Fm             # f(p) acting on q-grid functions
        self.Zh = self.Xl.copy()                                  # f(q0) acting on p0-grid functions
        self.Xh = np.diag(sc(self.p)).astype(complex)
        self.Zl = np.diag(sc(self.q)).astype(complex)
        self.Il = np.eye(n, dtype=complex)

    def grids(self, rhos):
        g0 = self.Phip @ rhos[0] @ self.Phip.conj().T
        gl = [self.Phiq @ rhos[j] @ self.Phiq.conj().T for j in (1, 2, 3)]
        return g0, gl

    def contract(self, X0, Xls, g0, gl):
        """Tr[U^dag (X0 x X1 x X2 x X3) U rho]: Sum_pp' X0[p,p'] r0[p',p] prod_j E (Xj o rj^T) E^dag."""
        acc = X0 * g0.T
        for Xj, rj in zip(Xls, gl):
            K = Xj * rj.T
            acc = acc * (self.E @ K @ self.E.conj().T)
        return acc.sum()
