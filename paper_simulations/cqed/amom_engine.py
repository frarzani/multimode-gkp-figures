"""Section VII numerical routines: amom engine."""

from itertools import product
import numpy as np
from scipy.fft import fft, ifft
from common12 import comb, ck
SQ = np.sqrt(np.pi)
EPS10 = float(np.arctanh(0.1))
T_GAP, T_ROT, T_RESET, RATE = 0.072, 0.048 / np.pi, 0.8, 0.12      # stareng clock
YALE_RESET, NORD_RESET, PI_TIME = 2.78, 1.0, 0.024
FORCE_CAP, ROT_CAP, SEED_CAP = 2.24, np.pi / 2, 15.0


def shift_into(arr, n):
    """out(x) = arr(x - n h), zero fill (last axis)."""
    if n == 0:
        return arr.copy()
    out = np.zeros_like(arr)
    if n > 0:
        out[..., n:] = arr[..., :-n]
    else:
        out[..., :n] = arr[..., -n:]
    return out


class Grid:
    def __init__(self, pts=16, half=16):
        self.pts, self.half = pts, half
        self.h = SQ / pts
        self.x = np.arange(-half * pts, half * pts + 1) * self.h
        self.omega = 2 * np.pi * np.fft.fftfreq(len(self.x), d=self.h)


class Target:
    def __init__(self, grid, eps=EPS10):
        self.g, self.eps = grid, eps
        f = comb(grid.x, eps)
        self.f = f                                             # f[0]: comb on 2 sqrt(pi) Z, f[1]: on 2 sqrt(pi) Z + sqrt(pi)
        W = 40
        xw = np.arange(-W * grid.pts, W * grid.pts + 1) * grid.h
        fw = comb(xw, eps)
        n = np.array([[np.sum(fw[a] * fw[b]) * grid.h for b in range(2)] for a in range(2)])
        self.n = n
        self.Nt = n[0, 0] ** 4 + 2 * n[0, 1] ** 4 + n[1, 1] ** 4


def rot(g, e, c, s):
    return c * g + s * e, -s * g + c * e


def tshift(g, e, n):
    plus = shift_into((g + e) * .5, n)
    minus = shift_into((g - e) * .5, -n)
    return plus + minus, plus - minus


def run_single(gates, vals, seed, grid, spin=0):
    """Single-mode sequence in p-rep from a seed (function values); returns (g, e) after the last gate."""
    z = (seed.astype(complex), np.zeros_like(seed, dtype=complex)) if spin == 0 else \
        (np.zeros_like(seed, dtype=complex), seed.astype(complex))
    x = grid.x
    for (kind, arg), v in zip(gates, vals):
        if kind == 'R':
            z = rot(z[0], z[1], np.cos(v), np.sin(v))
        elif kind == 'T':
            z = tshift(z[0], z[1], int(arg) * grid.pts // 2)
        elif kind == 'K':
            z = rot(z[0], z[1], np.cos(v * x), np.sin(v * x))
        elif kind == 'D':                                     # unconditional translation of q by -v (phase)
            ph = np.exp(1j * v * x)
            z = (ph * z[0], ph * z[1])
        else:
            raise ValueError(kind)
    return z


def seed_p(db, grid):
    w = 10 ** (-db / 20)
    v = np.exp(-grid.x ** 2 / (2 * w * w))
    return v / np.sqrt(np.sum(v * v) * grid.h)


class FourModeState:
    """dict label (s1, s2, s3) -> (g, e) arrays over p_4."""

    def __init__(self, phi_g, phi_e):
        self.d = {(0, 0, 0): (phi_g.astype(complex), phi_e.astype(complex))}

    def apply(self, kind, arg, v, grid):
        x = grid.x
        if kind == 'R':
            c, s = np.cos(v), np.sin(v)
            self.d = {k: rot(g, e, c, s) for k, (g, e) in self.d.items()}
        elif kind == 'K':
            c, s = np.cos(v * x), np.sin(v * x)
            self.d = {k: rot(g, e, c, s) for k, (g, e) in self.d.items()}
        elif kind == 'D':
            ph = np.exp(1j * v * x)
            self.d = {k: (ph * g, ph * e) for k, (g, e) in self.d.items()}
        elif kind == 'T':
            a = tuple(int(t) for t in arg)
            n4 = a[3] * grid.pts // 2
            new = {}
            for k, (g, e) in self.d.items():
                plus = shift_into((g + e) * .5, n4)
                minus = shift_into((g - e) * .5, -n4)
                kp = (k[0] + a[0], k[1] + a[1], k[2] + a[2])
                km = (k[0] - a[0], k[1] - a[1], k[2] - a[2])
                for kk, (dg, de) in ((kp, (plus, plus)), (km, (minus, -minus))):
                    if kk in new:
                        new[kk] = (new[kk][0] + dg, new[kk][1] + de)
                    else:
                        new[kk] = (dg, de)
            self.d = new
        else:
            raise ValueError(kind)


class Design:
    """single: list of gates for the mode-1..3 sequences (identical controls) or a list of three lists;
    four: gate list of the four-mode sequence.  Gates: ('R', None), ('T', k or tuple), ('K', None), ('D', None).
    Continuous parameters (R, K, D values) and the seeds (db13: modes 1-3, db4: mode 4) form the vector x."""

    def __init__(self, single, four, db13=10.0, db4=10.0, vals_single=None, vals_four=None, resets=(1, 1, 1, 1),
                 shared=True):
        self.shared = shared
        self.single = [list(single)] * 3 if shared else [list(s) for s in single]
        self.four = list(four)
        self.db13, self.db4 = db13, db4
        self.vs = [list(vals_single) if vals_single is not None else [0.0] * len(self.single[0])] * 3 if shared else \
            [list(v) for v in vals_single]
        self.vf = list(vals_four) if vals_four is not None else [0.0] * len(self.four)
        self.resets = tuple(resets)        # reset after seq of mode 1, 2, 3, and after the four-mode sequence

    # ---- parameters
    def cont_idx(self, gates):
        return [i for i, (k, _) in enumerate(gates) if k in ('R', 'K', 'D')]

    def pack(self):
        x = [self.db13, self.db4]
        lists = [0] if self.shared else [0, 1, 2]
        for j in lists:
            x += [self.vs[j][i] for i in self.cont_idx(self.single[j])]
        x += [self.vf[i] for i in self.cont_idx(self.four)]
        return np.array(x, float)

    def unpack(self, x):
        self.db13, self.db4 = float(x[0]), float(x[1])
        p = 2
        lists = [0] if self.shared else [0, 1, 2]
        for j in lists:
            vs = list(self.vs[j])
            for i in self.cont_idx(self.single[j]):
                vs[i] = float(x[p])
                p += 1
            self.vs[j] = vs
        if self.shared:
            self.vs = [self.vs[0]] * 3
        vf = list(self.vf)
        for i in self.cont_idx(self.four):
            vf[i] = float(x[p])
            p += 1
        self.vf = vf
        return self

    def bounds(self):
        b = [(0.0, SEED_CAP), (0.0, SEED_CAP)]
        lists = [0] if self.shared else [0, 1, 2]
        for j in lists:
            b += [(-ROT_CAP, ROT_CAP) if self.single[j][i][0] == 'R' else (-FORCE_CAP, FORCE_CAP)
                  for i in self.cont_idx(self.single[j])]
        b += [(-ROT_CAP, ROT_CAP) if self.four[i][0] == 'R' else (-FORCE_CAP, FORCE_CAP) for i in self.cont_idx(self.four)]
        return b

    def copy(self):
        d = Design(self.single if not self.shared else self.single[0], self.four, self.db13, self.db4,
                   self.vs if not self.shared else self.vs[0], self.vf, self.resets, self.shared)
        return d

    def describe(self):
        return dict(single=[[[k, a] for k, a in s] for s in self.single], four=[[k, list(a) if isinstance(a, tuple) else a]
                    for k, a in self.four], db13=self.db13, db4=self.db4, vals_single=self.vs, vals_four=self.vf,
                    resets=list(self.resets), shared=self.shared)

    @classmethod
    def from_description(cls, d):
        four = [(k, tuple(a) if isinstance(a, list) else a) for k, a in d['four']]
        single = [[(k, a) for k, a in s] for s in d['single']]
        if d['shared']:
            return cls(single[0], four, d['db13'], d['db4'], d['vals_single'][0], d['vals_four'], d['resets'], True)
        return cls(single, four, d['db13'], d['db4'], d['vals_single'], d['vals_four'], d['resets'], False)

    # ---- clock (stareng serial clock; Sec. VII accounting for resets)
    def seq_time(self, gates, vals):
        t = 0.0
        for (k, a), v in zip(gates, vals):
            if k == 'R':
                t += T_ROT * abs(v)
            elif k == 'T':
                if isinstance(a, tuple):
                    t += sum(abs(ai) * .5 + T_GAP for ai in a if ai != 0)
                else:
                    t += abs(a) * .5 + T_GAP
            elif k == 'K':
                t += abs(v) / SQ + T_GAP
        return t

    def clock(self):
        """Stareng-convention clock (seeds serial, 0.8 us per inter-sequence reset, 3 such resets)."""
        t_seed = np.log(10) / 20 / RATE
        seeds = (3 * self.db13 + self.db4) * t_seed
        ts = sum(self.seq_time(self.single[j], self.vs[j]) for j in range(3))
        tf = self.seq_time(self.four, self.vf)
        nres = sum(self.resets[:3])
        return float(seeds + ts + tf + T_RESET * nres)

    def full_clock(self, device='yale'):
        """Sec. VII schedule: initial reset + one after each sequence that is reset (the last one included),
        each preceded by a pi rotation (except the initial one)."""
        r = YALE_RESET if device == 'yale' else NORD_RESET
        nres_between = sum(self.resets[:3])
        n_after = nres_between + int(self.resets[3])
        return self.clock() - T_RESET * nres_between + (1 + n_after) * r + n_after * PI_TIME

    def ecd_count(self):
        def cnt(gates, vals):
            c = 0
            for (k, a), v in zip(gates, vals):
                if k == 'T':
                    c += sum(1 for ai in a if ai != 0) if isinstance(a, tuple) else int(a != 0)
                elif k == 'K' and abs(v) > 1e-9:
                    c += 1
            return c
        return sum(cnt(self.single[j], self.vs[j]) for j in range(3)) + cnt(self.four, self.vf)


class Evaluator:
    def __init__(self, grid=None, eps=EPS10):
        self.g = grid or Grid()
        self.t = Target(self.g, eps)
        self.zq = np.sign(np.cos(SQ * self.g.omega))           # Zbar = sgn cos(sqrt(pi) q) in the p-rep (via FFT)
        c = np.cos(SQ * self.g.x)
        self.xp = np.where(np.abs(c) < 1e-9, 0.0, np.sign(c))  # Xbar = sgn cos(sqrt(pi) p), diagonal; 0 on bin edges

    # single-mode maps M[s_in][s_out](p)
    def single_maps(self, d):
        seed = seed_p(d.db13, self.g)
        maps = []
        for j in range(3):
            M = []
            for si in (0, 1):
                g, e = run_single(d.single[j], d.vs[j], seed, self.g, spin=si)
                M.append((g, e))
            maps.append(M)
        return maps

    def four_maps(self, d):
        seed = seed_p(d.db4, self.g)
        out = []
        for si in (0, 1):
            st = FourModeState(seed if si == 0 else 0 * seed, seed if si == 1 else 0 * seed)
            for (k, a), v in zip(d.four, d.vf):
                st.apply(k, a, v, self.g)
            out.append(st.d)
        return out

    def H(self, h, s):
        """[a] overlaps int f_a(p) h(p - s sqrt(pi)/2) dp."""
        n = s * self.g.pts // 2
        hs = shift_into(h, n)
        return np.array([np.sum(self.t.f[a] * hs) * self.g.h for a in range(2)])

    def fidelity(self, d, return_parts=False):
        g = self.g
        maps = self.single_maps(d)
        fm = self.four_maps(d)
        labels = sorted(set(fm[0]) | set(fm[1]))
        # O4[s_in][label][a][s_out] = <f_a | Phi^{s_in}_{label, s_out}>
        O4 = np.zeros((2, len(labels), 2, 2), complex)
        for si in range(2):
            for li, lab in enumerate(labels):
                if lab in fm[si]:
                    for so in range(2):
                        ph = fm[si][lab][so]
                        O4[si, li, :, so] = [np.sum(self.t.f[a] * ph) * g.h for a in range(2)]
        # Hj[j][s_in][s_out][label][a]
        Hm = np.zeros((3, 2, 2, len(labels), 2), complex)
        cache = {}
        for j in range(3):
            for si in range(2):
                for so in range(2):
                    h = maps[j][si][so]
                    for li, lab in enumerate(labels):
                        key = (j, si, so, lab[j])
                        if key not in cache:
                            cache[key] = self.H(h, lab[j])
                        Hm[j, si, so, li] = cache[key]
        r = d.resets
        # chain over modes 1..3 then the four-mode sequence.  A[a, label, out-state of the running qubit] with
        # incoherent sums at resets: keep a list of coherent branches (records) as arrays over (a, label, s).
        # start: qubit |0>
        branches = [np.ones((2, len(labels), 1), complex) * np.array([1.0, 0.0])[None, None, :]]   # [a, L, s]
        for j in range(3):
            new = []
            for X in branches:
                Y = np.einsum('als,stla->alt', X, Hm[j])                            # s_in -> s_out
                if r[j]:
                    for so in range(2):
                        e = np.zeros_like(Y)
                        e[:, :, 0] = Y[:, :, so]                                     # reset to |0>
                        new.append(e)
                else:
                    new.append(Y)
            branches = new
        F = 0.0
        for X in branches:
            amp = np.einsum('als,slao->o', X, O4)                                  # sum over a, label, s_in
            F += float(np.sum(np.abs(amp) ** 2))
        F /= self.t.Nt
        if return_parts:
            return F, dict(labels=labels, n_branches=len(branches))
        return F

    # ---------------------------------------------------------------- photon audit (exact, reset designs only)
    def _n_pair(self, a, b):
        """<a| n |b> for single-mode p-rep functions (q = i d/dp)."""
        g = self.g
        p2 = np.sum(np.conj(a) * g.x ** 2 * b) * g.h
        da = ifft(1j * g.omega * fft(a))
        db = ifft(1j * g.omega * fft(b))
        q2 = np.sum(np.conj(da) * db) * g.h
        ov = np.sum(np.conj(a) * b) * g.h
        return 0.5 * (p2 + q2 - ov)

    def photon_audit(self, d):
        """Mean photon number of each cavity at every gate endpoint (reset design: resets after modes 1-3)."""
        assert all(d.resets[:3]), 'photon audit implemented for the reset schedule'
        g = self.g
        trace = []
        seed13, seed4 = seed_p(d.db13, g), seed_p(d.db4, g)
        n_seed = [float(self._n_pair(seed13, seed13).real)] * 3 + [float(self._n_pair(seed4, seed4).real)]
        trace.append(('seeds', n_seed))
        outs = []
        for j in range(3):
            z = (seed13.astype(complex), np.zeros_like(seed13, dtype=complex))
            nj = []
            for idx, ((k, a), v) in enumerate(zip(d.single[j], d.vs[j])):
                z = self._step(z, k, a, v)
                if k != 'R':
                    nj.append(float(sum(self._n_pair(c, c).real for c in z)))
            outs.append(z)
            trace.append((f'seq{j + 1}', nj))
        # four-mode sequence: track the state, compute <n_j> after every T / K gate
        st = FourModeState(seed4, 0 * seed4)
        n4trace = []
        Gm = [{} for _ in range(3)]         # cached Gram / n-matrix elements per mode and shift difference / pair

        def mode_terms(j, s1, s2):
            key = (s1, s2)
            if key not in Gm[j]:
                h = outs[j]
                o, nn = 0j, 0j
                for c in h:
                    a_ = shift_into(c, s1 * g.pts // 2)
                    b_ = shift_into(c, s2 * g.pts // 2)
                    o += np.sum(np.conj(a_) * b_) * g.h
                    nn += self._n_pair(a_, b_)
                Gm[j][key] = (o, nn)
            return Gm[j][key]
        for (k, a), v in zip(d.four, d.vf):
            st.apply(k, a, v, g)
            if k == 'R':
                continue
            labs = list(st.d)
            n = np.zeros(4)
            for l1 in labs:
                for l2 in labs:
                    P = [np.sum(np.conj(st.d[l1][c]) * st.d[l2][c]) * g.h for c in range(2)]
                    P4 = sum(P)
                    N4 = sum(self._n_pair(st.d[l1][c], st.d[l2][c]) for c in range(2))
                    terms = [mode_terms(j, l1[j], l2[j]) for j in range(3)]
                    O = [t[0] for t in terms]
                    NN = [t[1] for t in terms]
                    n[3] += (N4 * O[0] * O[1] * O[2]).real
                    for j in range(3):
                        prod_o = P4
                        for i in range(3):
                            prod_o = prod_o * (NN[i] if i == j else O[i])
                        n[j] += prod_o.real
            n4trace.append(n.tolist())
        trace.append(('four', n4trace))
        peak = max(max(n_seed), max(max(t[1]) for t in trace[1:4] if t[1]), max(max(r) for r in n4trace))
        return float(peak), trace

    def _step(self, z, k, a, v):
        x = self.g.x
        if k == 'R':
            return rot(z[0], z[1], np.cos(v), np.sin(v))
        if k == 'T':
            return tshift(z[0], z[1], int(a) * self.g.pts // 2)
        if k == 'K':
            return rot(z[0], z[1], np.cos(v * x), np.sin(v * x))
        if k == 'D':
            ph = np.exp(1j * v * x)
            return (ph * z[0], ph * z[1])
        raise ValueError(k)

    # ---------------------------------------------------------------- binned decoded fidelity F_4
    def _Z(self, f):
        """Zbar = sgn cos(sqrt(pi) q) = sum_{k odd} ck(k) exp(i k sqrt(pi) q) on a p-rep function: an exact sum of
        grid translations by k sqrt(pi) = k * pts points (no FFT aliasing), truncated where the shift leaves the box."""
        n = len(f)
        out = np.zeros_like(f, dtype=complex)
        kmax = n // self.g.pts + 1
        for k in range(-kmax, kmax + 1, 1):
            if k % 2 == 0:
                continue
            out += ck(k) * shift_into(f, k * self.g.pts)
        return out

    def F4(self, d):
        """F_4 = (1/16) sum over the 16 elements Zbar^z Xbar_S (S even; per mode Z^z X^{s_j}, X acting first)."""
        assert all(d.resets[:3])
        g = self.g
        maps = self.single_maps(d)
        outs = [maps[j][0] for j in range(3)]                  # qubit started in |0> (reset design)
        fm = self.four_maps(d)[0]
        labs = list(fm)
        S_list = [S for S in product((0, 1), repeat=4) if sum(S) % 2 == 0]
        tot = 0.0
        cache = {}

        def op(f, z, s):
            if s:
                f = self.xp * f
            if z:
                f = self._Z(f)
            return f

        def single_elem(j, s1, s2, z, s):
            key = (j, s1, s2, z, s)
            if key not in cache:
                val = 0j
                for c in outs[j]:
                    a_ = shift_into(c, s1 * g.pts // 2)
                    b_ = shift_into(c, s2 * g.pts // 2)
                    val += np.sum(np.conj(a_) * op(b_, z, s)) * g.h
                cache[key] = val
            return cache[key]
        norm = 0j
        vals = {}
        for z in (0, 1):
            for S in S_list:
                acc = 0j
                for l1 in labs:
                    for l2 in labs:
                        e4 = sum(np.sum(np.conj(fm[l1][c]) * op(fm[l2][c], z, S[3])) * g.h for c in range(2))
                        pr = e4
                        for j in range(3):
                            pr = pr * single_elem(j, l1[j], l2[j], z, S[j])
                        acc += pr
                vals[(z,) + S] = acc
        norm = vals[(0, 0, 0, 0, 0)].real
        F4 = sum(v.real for v in vals.values()) / 16 / norm
        return float(F4), {str(k): float(v.real / norm) for k, v in vals.items()}


class ChainEvaluator(Evaluator):
    """Expectations of product operators for any reset pattern (resets after modes 1-3 or not), by a transfer-matrix
    contraction over the transmon index of the bond-2 chain.  Reduces to Evaluator.photon_audit / F4 with resets."""

    def _sm(self, d):
        return self.single_maps(d)          # maps[j][s_in] = (g, e) = components s_out

    def _W(self, maps, j, l1, l2, op):
        """W[(a1, a2), (b1, b2)] = <M_j[a1][b1](. - l1)| op |M_j[a2][b2](. - l2)>  (bra index 1, ket index 2)."""
        g = self.g
        W = np.zeros((2, 2, 2, 2), complex)
        for a1 in range(2):
            for b1 in range(2):
                bra = shift_into(maps[j][a1][b1], l1 * g.pts // 2)
                for a2 in range(2):
                    for b2 in range(2):
                        ket = shift_into(maps[j][a2][b2], l2 * g.pts // 2)
                        W[a1, a2, b1, b2] = op(bra, ket)
        return W.reshape(4, 4)

    def expect(self, d, four, ops, maps=None):
        """<Psi| prod_j op_j |Psi>.  four: [s_in] -> {label: (g, e)} (possibly a partial four-mode sequence);
        ops: list of 4 functions op(bra, ket) -> complex (mode 1..3 act on p-rep functions, mode 4 on Phi)."""
        g = self.g
        maps = maps or self._sm(d)
        labs = sorted(set(four[0]) | set(four[1]))
        R = np.zeros((4, 4))
        for b in range(2):
            R[b * 2 + b, 0] = 1.0           # trace (b1 = b2 = b) then |0><0|
        tot = 0j
        Wc = {}
        for l1 in labs:
            for l2 in labs:
                u = np.zeros(4, complex)
                u[0] = 1.0
                for j in range(3):
                    key = (j, l1[j], l2[j])
                    if key not in Wc:
                        Wc[key] = self._W(maps, j, l1[j], l2[j], ops[j])
                    u = u @ Wc[key]
                    if d.resets[j]:
                        u = u @ R
                P4 = np.zeros((2, 2), complex)
                for s1 in range(2):
                    for s2 in range(2):
                        if l1 in four[s1] and l2 in four[s2]:
                            P4[s1, s2] = sum(ops[3](four[s1][l1][c], four[s2][l2][c]) for c in range(2))
                tot += u @ P4.reshape(4)
        return tot

    def _ov(self, a, b):
        return np.sum(np.conj(a) * b) * self.g.h

    def photon_audit_chain(self, d):
        g = self.g
        maps = self._sm(d)
        seed13, seed4 = seed_p(d.db13, g), seed_p(d.db4, g)
        trace = [('seeds', [float(self._n_pair(seed13, seed13).real)] * 3 + [float(self._n_pair(seed4, seed4).real)])]
        # transmon state entering each single-mode sequence
        rho = np.array([[1, 0], [0, 0]], complex)
        for j in range(3):
            nj = []
            z0 = (seed13.astype(complex), 0 * seed13.astype(complex))
            z1 = (0 * seed13.astype(complex), seed13.astype(complex))
            zs = [z0, z1]
            for (k, a), v in zip(d.single[j], d.vs[j]):
                zs = [self._step(z, k, a, v) for z in zs]
                if k != 'R':
                    val = sum(rho[a1, a2] * sum(self._n_pair(zs[a2][c], zs[a1][c]) for c in range(2))
                              for a1 in range(2) for a2 in range(2))
                    nj.append(float(val.real))
            trace.append((f'seq{j + 1}', nj))
            new = np.zeros((2, 2), complex)
            for t1 in range(2):
                for t2 in range(2):
                    new[t1, t2] = sum(rho[s1, s2] * self._ov(maps[j][s2][t2], maps[j][s1][t1])
                                      for s1 in range(2) for s2 in range(2))
            rho = np.array([[1, 0], [0, 0]], complex) if d.resets[j] else new
        # four-mode sequence, gate by gate
        seed = seed_p(d.db4, g)
        sts = [FourModeState(seed, 0 * seed), FourModeState(0 * seed, seed)]
        rows = []
        idop = self._ov
        nop = lambda a, b: self._n_pair(a, b)  # noqa: E731
        for (k, a), v in zip(d.four, d.vf):
            for st in sts:
                st.apply(k, a, v, g)
            if k == 'R':
                continue
            four = [sts[0].d, sts[1].d]
            nrm = self.expect(d, four, [idop] * 4, maps).real
            row = []
            for j in range(4):
                ops = [idop] * 4
                ops[j] = nop
                row.append(float(self.expect(d, four, ops, maps).real / nrm))
            rows.append(row)
        trace.append(('four', rows))
        vals = trace[0][1] + [x for t in trace[1:4] for x in t[1]] + [x for r in rows for x in r]
        return float(max(vals)), trace

    def F4_chain(self, d):
        g = self.g
        maps = self._sm(d)
        four = self.four_maps(d)
        S_list = [S for S in product((0, 1), repeat=4) if sum(S) % 2 == 0]

        def mk(z, s):
            def op(bra, ket):
                f = ket
                if s:
                    f = self.xp * f
                if z:
                    f = self._Z(f)
                return np.sum(np.conj(bra) * f) * g.h
            return op
        vals = {}
        for z in (0, 1):
            for S in S_list:
                vals[(z,) + S] = self.expect(d, four, [mk(z, S[j]) for j in range(4)], maps)
        nrm = vals[(0, 0, 0, 0, 0)].real
        F4 = sum(v.real for v in vals.values()) / 16 / nrm
        return float(F4), {str(k): float(v.real / nrm) for k, v in vals.items()}
