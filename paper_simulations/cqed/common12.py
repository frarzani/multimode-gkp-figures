"""Section VII numerical routines: common12."""

import numpy as np
L = np.sqrt(np.pi)


def comb(x, eps, mmax=None):
    """Even-m and odd-m parts (f[0], f[1]) of the Fock-damped single-mode comb
    g(x) = sum_m exp(-pi s m^2/2) exp(-(x - m L / cosh eps)^2 / (2 s)), s = tanh eps."""
    s, ch = np.tanh(eps), np.cosh(eps)
    if mmax is None:
        mmax = int(np.ceil(np.max(np.abs(x)) * ch / L + 12 * np.sqrt(s) * ch / L + 8))
        mmax = max(mmax, int(np.ceil(12 / np.sqrt(np.pi * s))) + 2)
    f = np.zeros((2, len(x)))
    for m in range(-mmax, mmax + 1):
        w = np.exp(-np.pi * s * m * m / 2)
        if w < 1e-300:
            continue
        f[m % 2] += w * np.exp(-(x - m * L / ch) ** 2 / (2 * s))
    return f


def ck(k):
    """Fourier coefficient of sgn cos(L y) = sum_{k odd} ck(k) exp(i k L y)."""
    return 2 / np.pi * (-1) ** ((abs(k) - 1) // 2) / abs(k)
