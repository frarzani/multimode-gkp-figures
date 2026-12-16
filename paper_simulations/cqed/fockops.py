"""Section VII numerical routines: fockops."""

import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln
L = np.sqrt(np.pi)
EPS = 0.2


def ladder_ops(n):
    a = np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)
    return a, a.conj().T
_gen_cache = {}


def _gens(nbig):
    if nbig not in _gen_cache:
        a, ad = ladder_ops(nbig)
        _gen_cache[nbig] = (a, ad)
    return _gen_cache[nbig]
_loss_cache = {}


def loss_coeffs(eta, n, kmax=None):
    key = (round(float(eta), 15), n)
    if key in _loss_cache:
        return _loss_cache[key]
    if kmax is None:
        kmax = n - 1
    m = np.arange(n)
    coeffs = []
    if eta >= 1.0:
        coeffs = [np.ones((n, n))]
    else:
        le, l1 = np.log(eta), np.log1p(-eta)
        for k in range(0, kmax + 1):
            mm = m[: n - k]
            lb = gammaln(mm + k + 1) - gammaln(mm + 1) - gammaln(k + 1)
            lc = 0.5 * (lb[:, None] + lb[None, :]) + 0.5 * le * (mm[:, None] + mm[None, :]) + k * l1
            c = np.exp(lc)
            if k > 0 and c.max() < 1e-30:
                break
            coeffs.append(c)
    _loss_cache[key] = coeffs
    return coeffs


def loss(rho, eta):
    """Pure-loss channel with transmissivity eta on the last two axes (works on stacks, any operator)."""
    if eta >= 1.0:
        return rho.copy()
    n = rho.shape[-1]
    coeffs = loss_coeffs(eta, n)
    out = np.zeros_like(rho)
    for k, c in enumerate(coeffs):
        out[..., : n - k, : n - k] += c * rho[..., k:, k:]
    return out


def hermite_functions(x, n):
    """psi_0..psi_{n-1} at points x, shape (n, len(x))."""
    x = np.asarray(x, float)
    out = np.zeros((n, len(x)))
    out[0] = np.pi ** -0.25 * np.exp(-x * x / 2)
    if n > 1:
        out[1] = np.sqrt(2.0) * x * out[0]
    for k in range(1, n - 1):
        out[k + 1] = np.sqrt(2.0 / (k + 1)) * x * out[k] - np.sqrt(k / (k + 1)) * out[k - 1]
    return out


def gaussian_state(V, n):
    """Zero-mean single-mode Gaussian state with covariance V (2x2, diagonal), as an n x n Fock matrix."""
    vq, vp = V[0, 0], V[1, 1]
    assert abs(V[0, 1]) < 1e-12
    nu = 2 * np.sqrt(vq * vp)
    r = -0.25 * np.log(vq / vp)
    nbar = (nu - 1) / 2
    if nbar < 1e-15:
        th = np.zeros(n)
        th[0] = 1.0
    else:
        k = np.arange(n + 200)
        th = (nbar / (1 + nbar)) ** k / (1 + nbar)
    nb = n + 200
    a, ad = _gens(nb)
    S = expm(0.5 * r * (a @ a - ad @ ad))
    thd = np.zeros(nb)
    thd[: len(th)] = th[:nb]
    rho = (S * thd[None, :]) @ S.conj().T
    return rho[:n, :n]


def comb_parts(x, eps=EPS, mmax=40):
    s, ch = np.tanh(eps), np.cosh(eps)
    f = np.zeros((2, len(x)))
    for m in range(-mmax, mmax + 1):
        f[m % 2] += np.exp(-(x - m * L / ch) ** 2 / (2 * s) - (m * L) ** 2 * s / 2)
    return f


def cell_quadrature(n, which, scale=1.0, half_cells=24, order=80):
    """Fock matrix of sgn cos(scale*L*x) for x=q ('q') or x=p ('p')."""
    gx, gw = np.polynomial.legendre.leggauss(order)
    width = L / scale
    M = np.zeros((n, n))
    for k in range(-half_cells, half_cells + 1):
        lo, hi = (k - 0.5) * width, (k + 0.5) * width
        xs = 0.5 * (hi - lo) * gx + 0.5 * (hi + lo)
        ws = 0.5 * (hi - lo) * gw
        H = hermite_functions(xs, n)
        sgn = 1.0 if k % 2 == 0 else -1.0
        M += sgn * (H * ws[None, :]) @ H.T
    if which == 'q':
        return M.astype(complex)
    ph = 1j ** (np.arange(n)[:, None] - np.arange(n)[None, :])
    return M * ph


def position_grid_matrix(x, n):
    """Phi[x, n] = <x|n> * sqrt(dx) for a uniform grid."""
    dx = x[1] - x[0]
    return (hermite_functions(x, n) * np.sqrt(dx)).T


def momentum_grid_matrix(p, n):
    dp = p[1] - p[0]
    return (hermite_functions(p, n) * np.sqrt(dp)).T * ((-1j) ** np.arange(n))[None, :]


def gaussian_cov_after_squeeze_loss(V0, direction, r_total, rate, kappa):
    """Covariance after squeezing by r_total at |rdot|=rate with simultaneous loss kappa.
    direction='q' squeezes q (q-variance shrinks), 'p' squeezes p. V0 diagonal 2x2.
    dV/dt = A V + V A + kappa (I/2 - V), A=diag(-rdot, rdot) for q-squeezing."""
    t = abs(r_total) / rate
    sg = -1.0 if direction == 'q' else 1.0
    rdot = rate * np.sign(r_total)
    out = np.zeros((2, 2))
    for i, a in enumerate((sg * rdot, -sg * rdot)):
        lam = 2 * a - kappa
        e = np.exp(lam * t)
        if abs(lam) < 1e-14:
            out[i, i] = V0[i, i] + kappa * 0.5 * t
        else:
            out[i, i] = V0[i, i] * e + kappa * 0.5 * (e - 1) / lam
    return out, t


def loss_cov(V, eta):
    return eta * V + (1 - eta) / 2 * np.eye(2)


class FastDisp:
    """D(r) for complex r via D(r)=exp(i rq rp/2) exp(-i rq p) exp(i rp q) with p = U q U^dag,
    q = V diag(lam) V^T in an enlarged truncated space; returns the top-left N x N block."""

    def __init__(self, N, extra):
        self.N, self.nb = N, N + extra
        a, ad = ladder_ops(self.nb)
        q = ((a + ad) / np.sqrt(2)).real
        lam, V = np.linalg.eigh(q)
        self.lam = lam
        u = (-1j) ** np.arange(self.nb)          # p = U q U^dag with U=diag(u)?  checked below
        p = (a - ad) / (1j * np.sqrt(2))
        Ud = np.diag(u)
        if not np.allclose(Ud @ q @ Ud.conj().T, p, atol=1e-12):
            u = (1j) ** np.arange(self.nb)
            Ud = np.diag(u)
            assert np.allclose(Ud @ q @ Ud.conj().T, p, atol=1e-12)
        self.left = (u[:, None] * V)[:N]          # rows of U V
        self.M = V.T @ (u.conj()[:, None] * V)    # V^T U^dag V
        self.right = V.T[:, :N]                   # columns of V^T

    def __call__(self, r):
        r = np.asarray(r, complex)
        ph = np.exp(0.5j * r[0] * r[1])
        X = np.exp(-1j * r[0] * self.lam)[:, None] * self.M * np.exp(1j * r[1] * self.lam)[None, :]
        return ph * (self.left @ X @ self.right)

    def stack(self, rs):
        rs = np.asarray(rs, complex).reshape(-1, 2)
        out = np.empty((len(rs), self.N, self.N), complex)
        for i, r in enumerate(rs):
            out[i] = self(r)
        return out
