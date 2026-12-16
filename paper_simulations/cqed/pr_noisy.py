"""Section VII numerical routines: pr noisy."""

import itertools
import numpy as np
from scipy.fft import fft, ifft
import pr_engine as E
import tier1_sum as TS
import tier1_halfstab as TH
import tier1_params as TP
SQ = E.SQ
X2 = np.array([[0, 1], [1, 0]], complex)
Y2 = np.array([[0, -1j], [1j, 0]], complex)


def rx(t):
    return np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * X2


def ry(t):
    return np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * Y2


class GridOps:
    def __init__(self, x, exact=False):
        self.x = x
        self.h = x[1] - x[0]
        self.omega = 2 * np.pi * np.fft.fftfreq(len(x), d=self.h)
        self.exact = exact
        if exact:
            c = np.cos(SQ * x)
            self.zq = np.where(np.abs(c) < 1e-9, 0.0, np.sign(c))
            pts = SQ / self.h
            assert abs(pts - round(pts)) < 1e-9, 'exact Xbar needs sqrt(pi) to be a whole number of grid steps'
            self.pts = int(round(pts))
            kmax = len(x) // self.pts + 1
            self.xk = [(k, 2 / np.pi * (-1) ** ((abs(k) - 1) // 2) / abs(k)) for k in range(-kmax, kmax + 1) if k % 2]
        else:
            self.zq = np.sign(np.cos(SQ * x))
        self.xp = np.sign(np.cos(SQ * self.omega))

    def _xbar(self, psi):
        """Exact binned Xbar on axis 0: sum_{k odd} ck(k) psi(x + k sqrt(pi)) (zero fill outside the box)."""
        out = np.zeros_like(psi)
        n = psi.shape[0]
        for k, c in self.xk:
            s = k * self.pts
            if abs(s) >= n:
                continue
            if s > 0:
                out[:n - s] += c * psi[s:]
            else:
                out[-s:] += c * psi[:n + s]
        return out

    def D(self, r, psi):
        """D(r) psi for complex r = (r_q, r_p), psi (Nx, ...): D(r) = exp(i(r_p q - r_q p))
        = exp(-i r_q r_p/2) exp(i r_p q) exp(-i r_q p) (fockops.FastDisp convention)."""
        rq, rp = complex(r[0]), complex(r[1])
        sh = ifft(fft(psi, axis=0) * np.exp(-1j * self.omega * rq).reshape((-1,) + (1,) * (psi.ndim - 1)), axis=0)
        return np.exp(-0.5j * rq * rp) * np.exp(1j * rp * self.x).reshape((-1,) + (1,) * (psi.ndim - 1)) * sh

    def Dbatch(self, rs, fpsi):
        """D(r_Q) psi for many complex r_Q (nQ, 2) at once; fpsi = fft(psi, axis=0) of psi (Nx, r).
        Returns (Nx, nQ, r)."""
        rq, rp = rs[:, 0].astype(complex), rs[:, 1].astype(complex)
        sh = ifft(fpsi[:, None, :] * np.exp(-1j * np.outer(self.omega, rq))[:, :, None], axis=0)
        return (np.exp(-0.5j * rq * rp)[None, :, None] * np.exp(1j * np.outer(self.x, rp))[:, :, None]) * sh

    def opb(self, name, psi):
        """Binned single-mode operators on (Nx, nQ, r) arrays."""
        if name == 'I':
            return psi
        if self.exact:
            zq = self.zq.reshape((-1,) + (1,) * (psi.ndim - 1))
            if name == 'Z':
                return zq * psi
            if name == 'X':
                return self._xbar(psi)
            if name == 'ZX':
                return zq * self._xbar(psi)
            if name == 'XZ':
                return self._xbar(zq * psi)
            raise ValueError(name)
        if name == 'Z':
            return self.zq[:, None, None] * psi
        if name == 'X':
            return ifft(fft(psi, axis=0) * self.xp[:, None, None], axis=0)
        if name == 'ZX':
            return self.zq[:, None, None] * ifft(fft(psi, axis=0) * self.xp[:, None, None], axis=0)
        if name == 'XZ':
            return ifft(fft(self.zq[:, None, None] * psi, axis=0) * self.xp[:, None, None], axis=0)
        raise ValueError(name)

    def op(self, name, psi):
        if name == 'I':
            return psi
        if self.exact:
            return self.opb(name, psi)
        if name == 'Z':
            return self.zq[:, None] * psi
        if name == 'X':
            return ifft(fft(psi, axis=0) * self.xp[:, None], axis=0)
        if name == 'ZX':
            return self.zq[:, None] * ifft(fft(psi, axis=0) * self.xp[:, None], axis=0)
        raise ValueError(name)


def omega2(r, s):
    return r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
GROUP = [(z,) + S for z in (0, 1) for S in itertools.product((0, 1), repeat=4) if sum(S) % 2 == 0]


def group_ops(key):
    z, S = key[0], key[1:]
    return [('ZX' if S[j] else 'Z') if z else ('X' if S[j] else 'I') for j in range(4)]


def ename(key):
    z, S = key[0], key[1:]
    return (('ZZZZ' if z else '') + ('X' + ''.join(str(j + 1) for j in range(4) if S[j]) if any(S) else '')) or 'I'


def _hermite(nmax, x):
    out = np.zeros((nmax + 1, x.size))
    out[0] = np.pi ** -0.25 * np.exp(-x ** 2 / 2)
    if nmax >= 1:
        out[1] = np.sqrt(2.0) * x * out[0]
    for k in range(1, nmax):
        out[k + 1] = np.sqrt(2.0 / (k + 1)) * x * out[k] - np.sqrt(k / (k + 1.0)) * out[k - 1]
    return out
