"""Conditional displacements and single-cavity propagation."""

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.fft import fft
HERE = Path(__file__).resolve().parent
import pr_engine as E
import pr_noisy as PN
TH, TS, TP = PN.TH, PN.TS, PN.TP
NT = TH.nt
from segmap import window_params
from fockops import loss, gaussian_state, gaussian_cov_after_squeeze_loss, loss_cov, cell_quadrature
from fockops import loss_coeffs
_FOCK_OPS = {}
_LC = {}


def loss_fast(rho, eta, tol=1e-18):
    """fockops.loss (pure loss, transmissivity eta, on the last two axes) with the Kraus-order series cut where every
    remaining coefficient is below tol (fockops cuts at 1e-30) and the products formed in place.  The dropped terms
    move population by k photons with weight < tol relative to the identity term."""
    if eta >= 1.0:
        return rho.copy()
    n = rho.shape[-1]
    key = (round(float(eta), 15), n, tol)
    if key not in _LC:
        cs = loss_coeffs(eta, n)
        last = 0
        for k, c in enumerate(cs):
            if c.max() >= tol:
                last = k
        _LC[key] = cs[:last + 1]
    cs = _LC[key]
    out = rho * cs[0]
    if len(cs) > 1:
        tmp = np.empty_like(rho)
        for k in range(1, len(cs)):
            t = tmp[..., :n - k, :n - k]
            np.multiply(rho[..., k:, k:], cs[k], out=t)
            out[..., :n - k, :n - k] += t
    return out


def fock_binned_ops(n, extra=160):
    """Tier 1's binned operators in Fock space (engine_star.Observables): Z = cell_quadrature(n, 'q'),
    X = cell_quadrature(n, 'p'), ZX = (Z X) and XZ = (X Z) formed in an enlarged space (parity4.zx_fock).
    O[op][m, n] = <m|op|n>."""
    if (n, extra) not in _FOCK_OPS:
        Zb = cell_quadrature(n + extra, 'q')
        Xb = cell_quadrature(n + extra, 'p')
        _FOCK_OPS[(n, extra)] = dict(I=np.eye(n, dtype=complex), Z=cell_quadrature(n, 'q'), X=cell_quadrature(n, 'p'),
                                     ZX=(Zb @ Xb)[:n, :n], XZ=(Xb @ Zb)[:n, :n])
    return _FOCK_OPS[(n, extra)]
import amom_engine as A
SQ = E.SQ
SQ_RATE, PI_TIME = 0.12, 0.024
Z2 = np.array([1.0, -1.0])
OPS = ('I', 'X', 'Z', 'ZX', 'XZ')
DAG = dict(I='I', X='X', Z='Z', ZX='XZ', XZ='ZX')
GROUP = PN.GROUP                       # 16 keys (z, S1..S4), S even
ename, group_ops = PN.ename, PN.group_ops
DESIGNS = {'amom_resets_N3sched': 'best with resets within Sec. VII N=3 schedule (<= 74.6 us Yale)'}
VARIANTS = {'headline': {}}


def model_for(dev, variant='headline'):
    return TP.device(dev, **VARIANTS[variant])
QUIET = TP.Tier1(device='noiseless', T1q=math.inf, T2Eq=math.inf, nth=0.0, T1c=math.inf, reset_us=0.0, p_g=0.0,
                 p_e=0.0, transmon_relax=False, thermal_in_gates=False, dephasing=False, pump_loss=False,
                 reset_failure=False, idle_discard=False, initial_reset=False, terminal_reset=False,
                 cavity_loss=False)


def log(msg, t0=[time.time()]):
    print(f'[{time.time() - t0[0]:.0f}s] {msg}', flush=True)


def load_design(name):
    if name not in DESIGNS:
        raise ValueError(name)
    rec = json.loads((HERE / 'controls/reduced.json').read_text())
    return A.Design.from_description(rec['design']), rec


def single_gates(d, j):
    """stareng hub gates of the single-mode sequence of cavity j: ('R', phi), ('T', k), ('K', a)."""
    out = []
    for (k, a), v in zip(d.single[j], d.vs[j]):
        if k == 'R':
            out.append(('R', float(v)))
        elif k == 'T':
            out.append(('T', int(a)))
        elif k == 'K':
            out.append(('K', float(v)))
        else:
            raise ValueError(k)
    return out


def four_gates(d, kick=3):
    """Four-mode gates: ('R', phi), ('T', (a1..a4)), ('K', {cavity: a})."""
    out = []
    for (k, a), v in zip(d.four, d.vf):
        if k == 'R':
            out.append(('R', float(v)))
        elif k == 'T':
            out.append(('T', tuple(int(t) for t in a)))
        elif k == 'K':
            out.append(('K', {kick: float(v)}))
        else:
            raise ValueError(k)
    return out


def rx(t):
    return PN.rx(t)


def ry(t):
    return PN.ry(t)


def single_events(gates, db=10.0):
    """Native events of a single-mode sequence: noise_tools.native_general's hub ladder (mode 0)."""
    c = SimpleNamespace(hub=list(gates), leaf=[], hub_db=db, leaf_db=db)
    return NT.native_general(c, 'single')['ladders'][0]


def four_events(gates, ncav=4):
    """Native events of a multi-cavity sequence, same synthesis as pr_noisy.parity_events / native_general:
    T(a) -> one X-basis ECD per cavity with a_j != 0 (index order), disp [0, a_j sqrt(pi)/2]; K -> Y-basis ECD with
    disp [-a, 0] on each listed cavity; R(phi) -> ry(-2 phi), 24 ns per pi."""
    ev = []

    def force(mode, dvec, size, basis):
        if size < 1e-14:
            return
        pre, post = (ry(-np.pi / 2), ry(np.pi / 2)) if basis == 'X' else (rx(np.pi / 2), rx(-np.pi / 2))
        half = size / (2 * SQ)
        dvec = np.array(dvec, float)
        ev.extend([dict(kind='rot', U=pre, dur=0.012), dict(kind='force', mode=mode, disp=dvec / 2, dur=half),
                   dict(kind='rot', U=rx(np.pi), dur=PI_TIME), dict(kind='force', mode=mode, disp=-dvec / 2, dur=half),
                   dict(kind='rot', U=rx(np.pi), dur=PI_TIME), dict(kind='rot', U=post, dur=0.012)])
    for g in gates:
        if g[0] == 'R':
            phi = g[1]
            if abs(phi) > 1e-14:
                ev.append(dict(kind='rot', U=ry(-2 * phi), dur=2 * abs(phi) * PI_TIME / np.pi))
        elif g[0] == 'T':
            for j in range(ncav):
                dd = g[1][j] * SQ / 2
                force(j, [0.0, dd], abs(dd), 'X')
        elif g[0] == 'K':
            for j in sorted(g[1]):
                a = g[1][j]
                force(j, [-a, 0.0], abs(a), 'Y')
        else:
            raise ValueError(g[0])
    return ev


def with_prerot(ev, pre):
    U, ang = pre
    ev = list(ev)
    if ang > 1e-12:
        ev.append(dict(kind='rot', U=U, dur=abs(ang) / np.pi * PI_TIME))
    return ev


def events_time(ev):
    return float(sum(e['dur'] for e in ev))


def single_transmon_state(gates_amom, vals, db, grid, spin=0):
    """Noiseless transmon state after a single-mode sequence (amom_engine p-representation)."""
    g, e = A.run_single(gates_amom, vals, A.seed_p(db, grid), grid, spin=spin)
    h = grid.h
    psi = [g, e]
    return np.array([[np.sum(np.conj(psi[t]) * psi[s]) * h for t in range(2)] for s in range(2)])


def four_transmon_state(d, ev=None, rho_in=None):
    """Noiseless transmon state after the four-mode sequence for the design's schedule (amom_engine), with the transmon
    entering in rho_in (2x2; |g><g| after a reset).  rho[s, s'] = sum over records and labels of the overlaps."""
    ev = ev or A.ChainEvaluator()
    g = ev.g
    maps = ev.single_maps(d)
    four = ev.four_maps(d)
    labs = sorted(set(four[0]) | set(four[1]))
    # single-mode chain over modes 1..3 as in ChainEvaluator.expect: transfer matrices over the transmon index
    R = np.zeros((4, 4))
    for b in range(2):
        R[b * 2 + b, 0] = 1.0
    out = np.zeros((2, 2), complex)
    Wc = {}
    for l1 in labs:
        for l2 in labs:
            u = np.zeros(4, complex)
            u[0] = 1.0
            for j in range(3):
                key = (j, l1[j], l2[j])
                if key not in Wc:
                    Wc[key] = ev._W(maps, j, l1[j], l2[j], ev._ov)
                u = u @ Wc[key]
                if d.resets[j]:
                    u = u @ R
            u = u.reshape(2, 2)                 # [a1 (bra), a2 (ket)] transmon entering the four-mode sequence
            for s in range(2):                  # ket output index
                for t in range(2):              # bra output index
                    val = 0j
                    for a1 in range(2):
                        for a2 in range(2):
                            if l1 in four[a1] and l2 in four[a2]:
                                val += u[a1, a2] * np.sum(np.conj(four[a1][l1][t]) * four[a2][l2][s]) * g.h
                    out[s, t] += val
    return out


class DispCache:
    """Segment maps of one force event (tier1_halfstab.run_local_ladder_split): L[s][t] = W0[s,t] D(A_s) D(B_t),
    R[s][t] = D(-F_t) D(-E_s), shared loss c^2; cached by (duration, velocity)."""

    def __init__(self, N, extra, maxsize=2048):
        self.N, self.extra = N, extra
        self.fd = TH.fastdisp(N, extra)
        self.c = {}
        self.maxsize = maxsize

    def maps(self, ch, dur, v):
        key = (round(float(dur), 14), round(float(v[0]), 13), round(float(v[1]), 13))
        if key in self.c:
            return self.c[key]
        VL = (Z2[:, None] * np.asarray(v, float)[None, :])[:, None, :]
        pr = ch.window(np.array([dur]), VL, VL)
        fd = self.fd
        DA = [fd(pr['A'][s]) for s in range(2)]
        DE = [fd(-pr['E'][s]) for s in range(2)]
        DB = [fd(pr['B'][s]) for s in range(2)]
        DF = [fd(-pr['F'][s]) for s in range(2)]
        Lm = [[pr['W0'][s, t] * (DA[s] @ DB[t]) for t in range(2)] for s in range(2)]
        Rm = [[DF[t] @ DE[s] for t in range(2)] for s in range(2)]
        out = (Lm, Rm, float(pr['c']) ** 2)
        if len(self.c) < self.maxsize:
            self.c[key] = out
        return out


def ladder_run(events, rho0, ch, cache):
    """tier1_halfstab.run_local_ladder_split for a stack of initial transmon (x) cavity states rho0 (n, 2, 2, N, N);
    returns the full blocks (n, 2, 2, N, N) after the events (no reset)."""
    rho = np.array(rho0, complex, copy=True)[:, None]                  # (n, 1, 2, 2, N, N) for _rotate
    pend = 0.0                       # idle loss during pulses commutes with them: folded into the next shared loss
    for e in events:
        if e['kind'] == 'rot':
            rho = _rotate(rho, e['U'])
            if e['dur'] > 0:
                pend += e['dur']
        elif e['kind'] == 'force':
            v = np.asarray(e['disp'], float) / e['dur']
            Lm, Rm, c2 = cache.maps(ch, e['dur'], v)
            Y = loss_fast(rho, c2 * math.exp(-ch.kappa * pend))
            pend = 0.0
            new = np.empty_like(rho)
            for s in range(2):
                for t in range(2):
                    new[:, :, s, t] = Lm[s][t] @ Y[:, :, s, t] @ Rm[s][t]
            rho = new
        else:
            raise ValueError(e['kind'])
    if pend > 0:
        rho = loss_fast(rho, math.exp(-ch.kappa * pend))
    return rho[:, 0]
_SW = {}


def _single_init(events, rho0, model, N, extra):
    _SW.update(events=events, rho0=rho0, model=model, ch=TH.Loss(model.kappa, 1.0), cache=DispCache(N, extra))


def _single_hist(task):
    w, js = task
    ev, _ = TH.variant(_SW['events'], js, _SW['model'])
    out = ladder_run(ev, _SW['rho0'], _SW['ch'], _SW['cache'])
    return w, js, out


def single_stage(events, rho0, model, N, nqf=4, nqp=2, samples=100, rng=None, procs=4, order0=False, extra=160,
                 full_blocks=False, verbose=True, sampled_only=False):
    """Jump series of one single-mode sequence on a stack of initial states rho0 (n, 2, 2, N, N).
    Returns dict(orders={0,1,2: (n, 2, 2, N, N) or (n, 2, N, N) diagonal blocks}, info): the weighted sum of the
    histories of each jump order (2 = sampled orders >= 2), before any reset.  sampled_only: only the sampled
    histories (orders >= 2) are run."""
    import multiprocessing as mp
    events = TH.with_generators(events)
    rng = rng or np.random.default_rng(1)
    hist, info = TH.histories(events, model, nqf, nqp, samples, rng, order0_only=order0)
    if sampled_only:
        hist = [(w, js) for w, js in hist if len(js) >= 2]
    n = rho0.shape[0]
    total = len(hist)
    shape = (n, 2, 2, N, N) if full_blocks else (n, 2, N, N)
    acc = {o: np.zeros(shape, complex) for o in (0, 1, 2)}
    t0 = time.time()
    if procs > 1 and len(hist) > 1:
        ctx = mp.get_context('fork')
        # the first history in the parent: the workers inherit its displacement cache
        _single_init(events, rho0, model, N, extra)
        w0, js0 = hist[0]
        _, _, out0 = _single_hist((w0, js0))
        acc[min(len(js0), 2)] += w0 * (out0 if full_blocks else np.stack([out0[:, 0, 0], out0[:, 1, 1]], axis=1))
        hist = hist[1:]
        with ctx.Pool(procs) as pool:
            it = pool.imap_unordered(_single_hist, hist, chunksize=4)
            for i, (w, js, out) in enumerate(it):
                o = min(len(js), 2)
                acc[o] += w * (out if full_blocks else np.stack([out[:, 0, 0], out[:, 1, 1]], axis=1))
                if verbose and (i + 1) % max(1, len(hist) // 4) == 0:
                    log(f'      single-mode histories {i + 1}/{len(hist)} [{time.time() - t0:.0f}s]')
    else:
        _single_init(events, rho0, model, N, extra)
        for w, js in hist:
            _, _, out = _single_hist((w, js))
            o = min(len(js), 2)
            acc[o] += w * (out if full_blocks else np.stack([out[:, 0, 0], out[:, 1, 1]], axis=1))
    info = dict(info, total=total)
    return dict(orders=acc, info=info)


def seed_cov(db, model, pumped=True):
    """Covariance of a p-squeezed seed right after its squeeze (pump-induced excess on the squeezed cavity)."""
    r = db * math.log(10) / 20
    V, _ = gaussian_cov_after_squeeze_loss(0.5 * np.eye(2), 'p', r, SQ_RATE,
                                           model.kappa + (model.kappa_sq if pumped else 0.0))
    return V, r / SQ_RATE


def _rotate(R, U):
    """U R U^dagger on the transmon axes (2, 3) of R (nkey, ntau, 2, 2, N, N); diagonal and anti-diagonal U fast."""
    if U[0, 1] == 0 and U[1, 0] == 0:
        d = U[[0, 1], [0, 1]]
        return R * (d[:, None] * d.conj()[None, :])[None, None, :, :, None, None]
    if U[0, 0] == 0 and U[1, 1] == 0:
        a, b = U[0, 1], U[1, 0]                       # U = [[0, a], [b, 0]]: R'[i, j] = U[i, k] R[k, l] conj U[j, l]
        out = np.empty_like(R)
        out[:, :, 0, 0] = a * np.conj(a) * R[:, :, 1, 1]
        out[:, :, 0, 1] = a * np.conj(b) * R[:, :, 1, 0]
        out[:, :, 1, 0] = b * np.conj(a) * R[:, :, 0, 1]
        out[:, :, 1, 1] = b * np.conj(b) * R[:, :, 0, 0]
        return out
    return np.einsum('ik,nmklab,jl->nmijab', U, R, U.conj(), optimize=True)


def _rotate_masked(R, mask, U):
    """U R U^dagger on the transmon axes of R (nkey, ntau, 2, 2, N, N), block by block, with the structural mask
    (nkey, 2, 2) of possibly nonzero blocks; returns (R, mask)."""
    nz = np.abs(U) > 0
    if nz[0, 1] or nz[1, 0]:
        if not (nz[0, 0] or nz[1, 1]):                         # anti-diagonal: blocks swap (both indices)
            a, b = U[0, 1], U[1, 0]
            out = np.empty_like(R)
            out[:, :, 0, 0] = (a * np.conj(a)) * R[:, :, 1, 1]
            out[:, :, 0, 1] = (a * np.conj(b)) * R[:, :, 1, 0]
            out[:, :, 1, 0] = (b * np.conj(a)) * R[:, :, 0, 1]
            out[:, :, 1, 1] = (b * np.conj(b)) * R[:, :, 0, 0]
            return out, mask[:, ::-1, ::-1].copy()
        # full: out[i, j] = sum_{k, l} U[i, k] conj(U[j, l]) R[k, l], per key over its nonzero blocks
        Uc = U.conj()
        out = np.zeros_like(R)
        newmask = np.zeros_like(mask)
        for n in range(R.shape[0]):
            kl = [(k, l) for k in range(2) for l in range(2) if mask[n, k, l]]
            if not kl:
                continue
            for i in range(2):
                for j in range(2):
                    terms = [(U[i, k] * Uc[j, l], k, l) for k, l in kl if U[i, k] != 0 and Uc[j, l] != 0]
                    if not terms:
                        continue
                    c, k, l = terms[0]
                    acc = c * R[n, :, k, l]
                    for c, k, l in terms[1:]:
                        acc += c * R[n, :, k, l]
                    out[n, :, i, j] = acc
                    newmask[n, i, j] = True
        return out, newmask
    d = U[[0, 1], [0, 1]]                                      # diagonal
    return R * (d[:, None] * d.conj()[None, :])[None, None, :, :, None, None], mask


def merge_rotations(ev, snap=1e-14):
    """Merge consecutive 'rot' events (no force in between) into one: product unitary (later @ earlier), summed
    duration.  Exact (cavity loss commutes with transmon operations); near-diagonal / anti-diagonal products are
    snapped to remove rounding residue of basis changes that cancel."""
    out = []
    for e in ev:
        if e['kind'] == 'rot' and out and out[-1]['kind'] == 'rot':
            p = out[-1]
            out[-1] = dict(kind='rot', U=e['U'] @ p['U'], dur=p['dur'] + e['dur'])
        else:
            out.append(dict(e))
    for e in out:
        if e['kind'] == 'rot':
            U = np.array(e['U'], complex)
            m = np.max(np.abs(U))
            if m > 0:
                if abs(U[0, 1]) < snap * m and abs(U[1, 0]) < snap * m:
                    U[0, 1] = U[1, 0] = 0.0
                elif abs(U[0, 0]) < snap * m and abs(U[1, 1]) < snap * m:
                    U[0, 0] = U[1, 1] = 0.0
            e['U'] = U
    return out


def columns(X, HF, tol=1e-11, hermitian=None):
    """Grid columns of a Fock operator X = sum_b |u_b><v_b| (eigen- or singular decomposition, tail below tol of the
    trace norm dropped).  Returns (left (Nx, r), right (Nx, r)) with the weights in the left columns."""
    X = np.asarray(X, complex)
    if hermitian is None:
        hermitian = np.allclose(X, X.conj().T, atol=1e-14 * max(1.0, np.max(np.abs(X))))
    if hermitian:
        Xh = 0.5 * (X + X.conj().T)
        lam, vec = np.linalg.eigh(Xh)
        order = np.argsort(-np.abs(lam))
        lam, vec = lam[order], vec[:, order]
        tot = np.sum(np.abs(lam))
        if tot == 0:
            return np.zeros((HF.shape[1], 0), complex), np.zeros((HF.shape[1], 0), complex)
        k = int(np.searchsorted(np.cumsum(np.abs(lam)), tot * (1 - tol)) + 1)
        k = min(k, len(lam))
        Vg = HF.T @ vec[:, :k]
        return Vg * lam[None, :k], Vg
    U, s, Vh = np.linalg.svd(X)
    tot = np.sum(s)
    if tot == 0:
        return np.zeros((HF.shape[1], 0), complex), np.zeros((HF.shape[1], 0), complex)
    k = int(np.searchsorted(np.cumsum(s), tot * (1 - tol)) + 1)
    k = min(k, len(s))
    return (HF.T @ U[:, :k]) * s[None, :k], HF.T @ Vh[:k].conj().T


class CheckStage:
    """One multi-cavity sequence (events) on the shared transmon under Tier 1, for one history at a time.

    kick: index of the cavity propagated in Fock space together with the transmon (the kicked cavity, Nk levels);
    every other cavity is a label cavity: its input components (Fock operators) are carried by z-labels and evaluated
    with the whole-window path-pair maps.  taus: initial transmon operators (list of 2x2); combos: list of
    (component index per label cavity, tau index, coefficient) that make up the input state
    sum_combo coef * (x)_j X_j[c_j] (x) tau (x) rho_kick."""

    def __init__(self, events, kick, model, x, tg, Nk, rho_kick, label_inputs, taus, combos, extra=160, ncav=4,
                 block_tol=1e-13, col_tol=1e-11, exact_ops=True, Np=180, ops='fock', mirror=True):
        self.events = TH.with_generators(events)
        self.kick, self.ncav = kick, ncav
        self.lab = [j for j in range(ncav) if j != kick]
        self.model, self.kappa = model, model.kappa
        self.ch = TH.Loss(model.kappa, 1.0)
        self.T_par = events_time(self.events)
        self.T_term = model.reset_us if model.terminal_reset else 0.0
        self.T_win = self.T_par + self.T_term
        self.x, self.tg = x, tg
        self.h = x[1] - x[0]
        self.go = PN.GridOps(x, exact=exact_ops)
        self.Nk = Nk
        self.cache = DispCache(Nk, extra)
        HF = PN._hermite(Nk - 1, x)
        self.gF = (HF @ tg.g.T) * self.h                                     # (Nk, 2) <n|g_a>
        # binned operators: 'fock' = Tier 1's cell-quadrature Fock matrices (exact integrals; label cavities through
        # a projection of their displaced grid columns onto Np Hermite functions); 'grid' = GridOps on the grid
        self.ops = ops
        if ops == 'fock':
            self.OF = fock_binned_ops(Nk)
            self.Np = Np
            self.HFp = PN._hermite(Np - 1, x) * self.h                        # projection (Np, Nx)
            self.OP = fock_binned_ops(Np)
        else:
            self.OF = {op: (HF @ self.go.opb(op, HF.T.astype(complex)[:, None, :])[:, 0, :]) * self.h for op in OPS}
        self.block_tol = block_tol
        self.mirror = mirror                      # False: keep every key (no Hermitian halving), for checks
        self.taus = [np.asarray(t, complex) for t in taus]
        self.combos = combos
        self.R0 = np.zeros((len(taus), 2, 2, Nk, Nk), complex)
        for m, tau in enumerate(self.taus):
            for s in range(2):
                for t in range(2):
                    self.R0[m, s, t] = tau[s, t] * rho_kick
        # label cavities: shared loss of the whole window, then grid columns per component
        c2 = math.exp(-self.kappa * self.T_win)
        self.label_cols = {}
        self.label_ranks = {}
        for j in self.lab:
            Nj = label_inputs[j][0].shape[0]
            HFj = PN._hermite(Nj - 1, x)
            cols = []
            for X in label_inputs[j]:
                Xl = loss(np.asarray(X, complex), c2) if c2 < 1 else np.asarray(X, complex)
                cols.append(columns(Xl, HFj, tol=col_tol))
            self.label_cols[j] = cols
            self.label_ranks[j] = [c[0].shape[1] for c in cols]
        self.fac_cache = {j: {} for j in self.lab}
        self.wts = dict(K=model.kept_weights(), D=(model.pg, model.pe), U=(1.0, 1.0))
        self.fg = fft(tg.g.T.astype(complex), axis=0)                       # (Nx, 2)
        self.fcols = {j: [(fft(L, axis=0), fft(R, axis=0)) for L, R in self.label_cols[j]] for j in self.lab}

    # -------------------------------------------------------------------------------------------- propagation
    def propagate(self, ev):
        """Kicked cavity + transmon in Fock space, label cavities by z-labels.  Blocks are processed one N x N matrix at
        a time (in cache) and structurally zero transmon blocks (after a label split, through diagonal / anti-diagonal
        pulses) are skipped; mask[n, s, t] marks the blocks that can be nonzero."""
        lab = self.lab
        nl = len(lab)
        L0 = tuple(() for _ in range(nl))
        keys = [(L0, L0)]
        R = self.R0[None].copy()                                           # (nkey, ntau, 2, 2, Nk, Nk)
        mask = (np.abs(self.R0).max(axis=(0, 3, 4)) > 0)[None]             # (nkey, 2, 2)
        durs = []
        fev = {j: [] for j in lab}                                         # per label cavity: (segment index, v)
        # idle loss of the kicked cavity commutes with transmon operations and with the label splits: it is
        # accumulated (pend) and applied together with the shared loss of the next kicked-cavity force (exact)
        pend = 0.0
        ntau = R.shape[1]
        for e in ev:
            if e['kind'] == 'rot':
                R, mask = _rotate_masked(R, mask, e['U'])
                if e['dur'] > 0:
                    pend += e['dur']
                    durs.append(e['dur'])
                continue
            j = e['mode']
            v = np.asarray(e['disp'], float) / e['dur']
            if j == self.kick:
                Lm, Rm, c2 = self.cache.maps(self.ch, e['dur'], v)
                eta = c2 * math.exp(-self.kappa * pend)
                pend = 0.0
                for n in range(len(keys)):
                    for s in range(2):
                        for t in range(2):
                            if not mask[n, s, t]:
                                continue
                            for m in range(ntau):
                                R[n, m, s, t] = Lm[s][t] @ loss_fast(R[n, m, s, t], eta) @ Rm[s][t]
            else:
                pend += e['dur']
                ji = lab.index(j)
                fev[j].append((len(durs), v))
                newkeys, idx = [], []
                for n, (Lk, Lb) in enumerate(keys):
                    diag = Lk == Lb
                    for s in range(2):
                        for t in range(2):
                            if not mask[n, s, t]:
                                continue
                            if diag and s > t and self.mirror:
                                continue
                            nk = (Lk[:ji] + (Lk[ji] + (int(Z2[s]),),) + Lk[ji + 1:],
                                  Lb[:ji] + (Lb[ji] + (int(Z2[t]),),) + Lb[ji + 1:])
                            newkeys.append(nk)
                            idx.append((n, s, t))
                newR = np.zeros((len(idx),) + R.shape[1:], complex)
                newmask = np.zeros((len(idx), 2, 2), bool)
                for i, (n, s, t) in enumerate(idx):
                    newR[i, :, s, t] = R[n, :, s, t]
                    newmask[i, s, t] = True
                keys, R, mask = newkeys, newR, newmask
            durs.append(e['dur'])
        self._pend = pend
        return keys, R, durs, fev

    # -------------------------------------------------------------------------------------------- label factors
    def _profiles(self, j, labels, durs, fev):
        """Time profile of each label (merged constant-velocity force intervals) and the velocity array."""
        t0 = np.concatenate([[0.0], np.cumsum(durs)])
        VL = np.zeros((len(labels), len(durs), 2))
        profs = []
        for li, l in enumerate(labels):
            segs = []
            for m, (k, v) in enumerate(fev[j]):
                vz = l[m] * v
                VL[li, k] = vz
                a, b = t0[k], t0[k + 1]
                if segs and abs(segs[-1][1] - a) < 1e-12 and np.allclose(segs[-1][2], vz, atol=1e-13):
                    segs[-1] = (segs[-1][0], b, segs[-1][2])
                else:
                    segs.append((a, b, vz))
            profs.append(tuple((round(a, 10), round(b, 10), round(float(vz[0]), 11), round(float(vz[1]), 11))
                               for a, b, vz in segs))
        return VL, profs

    def label_factors(self, j, pairs, durs, fev):
        """GF[c] (2, 2) and GT[c][op] for each needed (ket label, bra label) pair of label cavity j."""
        labels = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
        li = {l: i for i, l in enumerate(labels)}
        dd = list(durs) + ([self.T_term] if self.T_term > 0 else [])
        VL, profs = self._profiles(j, labels, dd, fev)
        cache = self.fac_cache[j]
        need = [p for p in pairs if (profs[li[p[0]]], profs[li[p[1]]]) not in cache]
        out = {}
        if need:
            pr = window_params(np.array(dd), VL, VL, self.kappa)
            A_, B_, Ef, Ff, W0 = pr['A'], pr['B'], pr['E'], pr['F'], pr['W0']
            go, h = self.go, self.h
            for (lk, lb) in need:
                P, Q = li[lk], li[lb]
                u = A_[P] + B_[Q]
                wv = -(Ef[P] + Ff[Q])
                ph = W0[P, Q] * np.exp(-0.5j * (PN.omega2(A_[P], B_[Q]) + PN.omega2(Ff[Q], Ef[P])))
                Ua = go.Dbatch(-np.conj(u)[None, :], self.fg)[:, 0, :]          # (Nx, 2) D(-conj u) g_a
                Va = go.Dbatch(wv[None, :], self.fg)[:, 0, :]                   # (Nx, 2) D(wv) g_b
                gf, gt = [], []
                for (Lc, Rc), (fL, fR) in zip(self.label_cols[j], self.fcols[j]):
                    if Lc.shape[1] == 0:
                        gf.append(np.zeros((2, 2), complex))
                        gt.append({op: 0j for op in OPS})
                        continue
                    left = (Ua.conj().T @ Lc) * h                                # (2, r) <g_a|D(u)|u_b>
                    right = (Rc.conj().T @ Va) * h                               # (r, 2) <v_b|D(wv)|g_b'>
                    gf.append(ph * (left @ right))
                    Du = go.Dbatch(u[None, :], fL)[:, 0, :]                      # (Nx, r) D(u) u_b
                    Dw = go.Dbatch(-np.conj(wv)[None, :], fR)[:, 0, :]           # (Nx, r) D(-conj wv) v_b
                    if self.ops == 'fock':
                        cu = self.HFp @ Du                                        # (Np, r) Hermite coefficients
                        cw = self.HFp @ Dw
                        M = cu @ cw.conj().T                                       # sum_b |D(u)u_b><D(-conj wv)v_b|
                        gt.append({op: ph * np.sum(self.OP[op] * M.T) for op in OPS})
                    else:
                        gt.append({op: ph * np.sum(Dw.conj() * go.opb(op, Du[:, None, :])[:, 0, :]) * h for op in OPS})
                cache[(profs[P], profs[Q])] = (gf, gt)
        for (lk, lb) in pairs:
            out[(lk, lb)] = cache[(profs[li[lk]], profs[li[lb]])]
        return out

    # -------------------------------------------------------------------------------------------- one history
    def history(self, w, jumps, group=True):
        """Values of one history (unweighted), one dict per combo group (retained-set groups of the pipeline)."""
        ngrp = 1 + max(c[3] for c in self.combos) if self.combos and len(self.combos[0]) > 3 else 1
        ev, _ = TH.variant(self.events, jumps, self.model)
        ev = merge_rotations(ev)
        keys, R, durs, fev = self.propagate(ev)
        nkey = len(keys)
        if nkey == 0:
            return [dict(F=0.0, trace_K=0.0, trace_D=0.0, trace_U=0.0, keys=0,
                         elements={ename(k): 0.0 for k in GROUP}) for _ in range(ngrp)]
        # terminal reset on the kicked cavity: class sums of the diagonal transmon blocks, loss over the reset and over
        # the idle time left pending after the last kicked-cavity force
        eta = math.exp(-self.kappa * (self.T_term + self._pend))
        X4 = {}
        for cls, (wg, we) in self.wts.items():
            Xc = wg * R[:, :, 0, 0] + we * R[:, :, 1, 1]                       # (nkey, ntau, Nk, Nk)
            X4[cls] = loss_fast(Xc, eta) if eta < 1 else Xc
        gF = self.gF
        F4f = np.einsum('na,kmnp,pb->kmab', gF.conj(), X4['K'], gF)         # <g_a|X|g_b>
        tr = {cls: np.einsum('kmnn->km', X4[cls]) for cls in X4}
        G4 = {op: np.einsum('kmnp,pn->km', X4['K'], self.OF[op]) for op in OPS} if group else None
        LF = {}
        for ji, j in enumerate(self.lab):
            pairs = sorted({(k[0][ji], k[1][ji]) for k in keys})
            LF[j] = self.label_factors(j, pairs, durs, fev)
        diag = np.array([k[0] == k[1] for k in keys])
        if not self.mirror:
            diag = np.ones(nkey, bool)            # every key counted once, no mirror terms
        off = ~diag
        names = [ename(g) for g in GROUP]
        gops = [group_ops(g) for g in GROUP]
        Fk = np.zeros((ngrp, nkey), complex)
        trk = {cls: np.zeros((ngrp, nkey), complex) for cls in tr}
        el = np.zeros((ngrp, len(GROUP), nkey), complex)
        eld = np.zeros((ngrp, len(GROUP), nkey), complex)
        nl = len(self.lab)
        for n, (Lk, Lb) in enumerate(keys):
            fac = [LF[j][(Lk[ji], Lb[ji])] for ji, j in enumerate(self.lab)]
            for c in self.combos:
                comp, m, coef = c[0], c[1], c[2]
                gi = c[3] if len(c) > 3 else 0
                gfs = [fac[ji][0][comp[ji]] for ji in range(nl)]
                gts = [fac[ji][1][comp[ji]] for ji in range(nl)]
                prodF = F4f[n, m]
                for gfj in gfs:
                    prodF = prodF * gfj
                Fk[gi, n] += coef * np.sum(prodF)
                pI = coef
                for gtj in gts:
                    pI = pI * gtj['I']
                for cls in tr:
                    trk[cls][gi, n] += pI * tr[cls][n, m]
                if group:
                    for q, ops in enumerate(gops):
                        val = coef * G4[ops[self.kick]][n, m]
                        vald = coef * G4[DAG[ops[self.kick]]][n, m]
                        for ji, j in enumerate(self.lab):
                            val = val * gts[ji][ops[j]]
                            vald = vald * gts[ji][DAG[ops[j]]]
                        el[gi, q, n] += val
                        eld[gi, q, n] += vald
        labels = {j: len({k[0][ji] for k in keys} | {k[1][ji] for k in keys}) for ji, j in enumerate(self.lab)}
        outs = []
        for gi in range(ngrp):
            F = float(np.real(np.sum(Fk[gi, diag]) + 2 * np.sum(Fk[gi, off]))) / self.tg.Nt
            out = dict(F=F, keys=nkey, labels=labels)
            for cls in trk:
                out['trace_' + cls] = float(np.real(np.sum(trk[cls][gi, diag]) + 2 * np.sum(trk[cls][gi, off])))
            if group:
                vals = {}
                for q, nm in enumerate(names):
                    v = np.sum(el[gi, q, diag]) + np.sum(el[gi, q, off]) + np.conj(np.sum(eld[gi, q, off]))
                    vals[nm] = float(np.real(v))
                out['elements'] = vals
                out['F4'] = float(sum(vals.values()) / 16)
            outs.append(out)
        return outs
