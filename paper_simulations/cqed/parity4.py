"""Section VII numerical routines: parity4."""

import itertools
import numpy as np
from fockops import hermite_functions
ELEMENTS = [(z, bits) for z in (0, 1) for bits in itertools.product((0, 1), repeat=4) if sum(bits) % 2 == 0]


def ename(z, bits):
    return f"g{z}_{''.join(map(str, bits))}"
NAMES = [ename(z, b) for z, b in ELEMENTS]
TRIVIAL = ename(0, (0, 0, 0, 0))


def summarize_group(vals):
    """vals: name -> complex expectation (identity may be missing; taken as 1)."""
    v = {k: complex(vals.get(k, 1.0)) for k in NAMES}
    v[TRIVIAL] = 1.0
    F4 = float(np.mean([v[k].real for k in NAMES]))
    X = float(np.mean([v[ename(0, b)].real for z, b in ELEMENTS if z == 0]))
    # class averages (z, s0, number of cavities 1-3 carrying X)
    cls = {}
    for z, b in ELEMENTS:
        key = f'z{z}_s{b[0]}_n{sum(b[1:])}'
        cls.setdefault(key, []).append(v[ename(z, b)].real)
    cls = {k: float(np.mean(x)) for k, x in cls.items()}
    return dict(F4=F4, Xpart=X, ZZZZ=float(v[ename(1, (0, 0, 0, 0))].real), classes=cls,
                imag_max=float(max(abs(x.imag) for x in v.values())))


class ChiGrid:
    """chi(u, v) on u = cL*(-Um..Um), v = cL*(-Vm..Vm) for (R,R,N,N) dyad stacks."""

    def __init__(self, N, cL, K, xmax=17.0, h=0.04):
        self.K, self.cL = K, cL
        self.Um, self.Vm = 2 * K, 4 * K
        x = np.arange(-xmax, xmax + 1e-9, h)
        self.x = x
        self.Phi0 = (hermite_functions(x, N) * np.sqrt(h)).T              # (G, N), real
        vfull = np.arange(-self.Vm, self.Vm + 1)
        self.vlive = vfull[np.abs(vfull * cL) <= 2 * xmax + 1.0]           # beyond: no overlap on the grid
        self.Phiv = np.stack([(hermite_functions(x + v * cL, N) * np.sqrt(h)).T for v in self.vlive])  # (V,G,N)
        self.PhivT = np.ascontiguousarray(np.transpose(self.Phiv, (1, 0, 2)))     # (G, V, N)
        u = cL * np.arange(-self.Um, self.Um + 1)
        self.E = np.exp(1j * np.outer(x, u))                                # (G, U)
        self.shift = np.exp(0.5j * np.outer(u, self.vlive * cL))            # (U, V)

    def chi(self, rho):
        """rho (R,R,N,N) -> chi (U, Vfull, R, R)."""
        R1, R2, N, _ = rho.shape
        B = np.einsum('klmn,xn->xmkl', rho, self.Phi0, optimize=True).reshape(len(self.x), N, R1 * R2)
        O = np.matmul(self.PhivT, B)                                        # (G, V, RR) = h rho(x+v, x)
        C = np.tensordot(self.E, O, axes=(0, 0))                            # (U, V, RR)
        C = C * self.shift[:, :, None]
        out = np.zeros((2 * self.Um + 1, 2 * self.Vm + 1, R1, R2), complex)
        out[:, self.vlive + self.Vm] = C.reshape(C.shape[0], C.shape[1], R1, R2)
        return out


def _series(K):
    ks = np.arange(1, K + 1, 2)
    ck = 4 / np.pi * (-1.0) ** ((ks - 1) // 2) / ks
    n = np.concatenate([ks, -ks])
    w = np.concatenate([ck, ck]) / 2
    return n, w


def group_value(chis, z, bits, K, Um, Vm, wd=None):
    """<ZZZZ^z X_S> in the output frame = Theta_c(U_SUM rho U_SUM^dag), from factory-frame chi grids.
    U_SUM (Heisenberg): q0 -> q0 + q1 + q2 + q3, qj -> qj, p0 -> p0, pj -> pj - p0 (as in engine_theta).
    chis[m]: (2Um+1, 2Vm+1, R, R) on integer index grids (scaled by cL inside)."""
    n, w = _series(K)
    ph = np.exp(-0.5j * np.pi * np.outer(n, n))                             # e^{-i pi a b / 2}, Z then X
    if z:
        a0s, wa0 = n, w
    else:
        a0s, wa0 = np.array([0]), np.array([1.0])
    R1, R2 = chis[0].shape[2:]
    A0 = len(a0s)
    Smax = 3 * K
    Ns = 2 * Smax + 1
    F = np.zeros((A0, Ns, R1, R2), complex)
    F[:, Smax] = 1.0
    for j in (1, 2, 3):
        cj = chis[j]
        if z:
            uidx = a0s[:, None] + n[None, :] + Um                           # (A0, Na)
        if bits[j]:
            vidx = n + Vm
            if z:
                G = cj[uidx][:, :, vidx]                                     # (A0, Na, Nb, R, R)
                T = np.einsum('a,ab,xabkl->xbkl', w, ph, G)                   # (A0, Nb, R, R)
            else:
                T = np.broadcast_to(cj[Um][vidx][None], (A0, len(n), R1, R2))
            Fn = np.zeros_like(F)
            for ib, b in enumerate(n):                                       # s -> s - b
                b = int(b)
                src = slice(max(0, b), Ns + min(0, b))
                dst = slice(max(0, -b), Ns + min(0, -b))
                Fn[:, dst] += w[ib] * T[:, ib][:, None] * F[:, src]
            F = Fn
        else:
            if z:
                T = np.einsum('a,xakl->xkl', w, cj[uidx][:, :, Vm])
            else:
                T = np.broadcast_to(cj[Um, Vm][None], (A0, R1, R2))
            F = F * T[:, None]
    c0 = chis[0][a0s + Um]                                                   # (A0, V, R, R)
    if bits[0]:
        b0s, wb0 = n, w
        ph0 = np.exp(-0.5j * np.pi * np.outer(a0s, n)) if z else np.ones((A0, len(n)))
    else:
        b0s, wb0 = np.array([0]), np.array([1.0])
        ph0 = np.ones((A0, 1))
    acc = np.zeros((A0, R1, R2), complex)
    s = np.arange(-Smax, Smax + 1)
    for ib, b0 in enumerate(b0s):
        v = b0 + s
        ok = np.abs(v) <= Vm
        cv = c0[:, v[ok] + Vm]
        acc += wb0[ib] * ph0[:, ib][:, None, None] * np.einsum('xskl,xskl->xkl', F[:, ok], cv)
    if wd is not None:          # Hermitian element, triangle dyads with weights 1 (diagonal) / 2
        return complex(np.einsum('x,xkl,kl->', wa0, acc, wd).real)
    return np.einsum('x,xkl->', wa0, acc)


def all_group_values(chis, K, Um, Vm, wd=None):
    return np.array([group_value(chis, z, b, K, Um, Vm, wd) for z, b in ELEMENTS])
