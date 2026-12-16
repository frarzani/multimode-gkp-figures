"""Section VII numerical routines: tier1 sum."""

import math
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, logm
from scipy.sparse.linalg import expm_multiply
from scipy.special import ndtri
from scipy.stats import qmc
import engine_A
import encoder_compilation as EC
from engine_star import fastdisp
from fockops import gaussian_state, gaussian_cov_after_squeeze_loss, loss, loss_cov
from parity4 import ChiGrid, all_group_values, summarize_group, NAMES, TRIVIAL
import sbs_lattice as SB
SQPI = math.sqrt(math.pi)
SQ_RATE = 0.12
PI_TIME = 0.024
EPS10 = math.atanh(0.1)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)


def rx(t):
    return expm(-0.5j * t * SX)


class FactoryLindblad:
    """Joint transmon (x) cavity density matrix as a vector of the four blocks rho_st (s, t in {g, e}), each N x N,
    column-stacked, block order (gg, ge, eg, ee)."""

    BLK = [(0, 0), (0, 1), (1, 0), (1, 1)]

    def __init__(self, N, model, kappa_extra=0.0):
        self.N = N
        self.m = model
        a = sp.csr_matrix(np.diag(np.sqrt(np.arange(1, N, dtype=float)), 1).astype(complex))
        ad = a.conj().T.tocsr()
        self.q = ((a + ad) / math.sqrt(2)).tocsr()
        self.p = ((a - ad) / (1j * math.sqrt(2))).tocsr()
        I = sp.identity(N, dtype=complex, format='csr')
        self.I = I
        num = (ad @ a).tocsr()
        self.Dloss = (sp.kron(a.conj(), a) - 0.5 * sp.kron(I, num) - 0.5 * sp.kron(num.T, I)).tocsr()
        self.II = sp.identity(N * N, dtype=complex, format='csr')
        self._cache = {}
        self.base = self._base(model.kappa + kappa_extra)

    def _blockmat(self, entries):
        """Sparse 4 x 4 block matrix from {(row block, col block): N^2 x N^2 matrix}."""
        rows = [[None] * 4 for _ in range(4)]
        for (r, c), M in entries.items():
            rows[r][c] = M if rows[r][c] is None else rows[r][c] + M
        for r in range(4):
            for c in range(4):
                if rows[r][c] is None:
                    rows[r][c] = sp.csr_matrix((self.N ** 2, self.N ** 2), dtype=complex)
        return sp.bmat(rows, format='csr')

    def _base(self, kappa):
        """Cavity loss on every block and the three transmon processes (block couplings)."""
        m = self.m
        ent = {}
        for i, (s, t) in enumerate(self.BLK):
            dec = 0.0
            # -1/2 {L^dag L, rho}: Gamma_dn |e><e|, Gamma_up |g><g|, gamma_z 1
            dec += 0.5 * m.gdn * ((s == 1) + (t == 1)) + 0.5 * m.gup * ((s == 0) + (t == 0)) + m.gz
            ent[(i, i)] = kappa * self.Dloss - dec * self.II
        # jumps: sigma_- rho sigma_+ : ee -> gg ; sigma_+ rho sigma_- : gg -> ee ; Z rho Z: sign of the off-diagonal blocks
        ent[(0, 3)] = ent.get((0, 3), 0) + m.gdn * self.II
        ent[(3, 0)] = ent.get((3, 0), 0) + m.gup * self.II
        for i, (s, t) in enumerate(self.BLK):
            ent[(i, i)] = ent[(i, i)] + m.gz * (1 if s == t else -1) * self.II
        return self._blockmat(ent)

    def force_L(self, v):
        key = ('f', round(v[0], 13), round(v[1], 13))
        if key not in self._cache:
            K = -(v[1] * self.q - v[0] * self.p)
            ent = {}
            z = (1.0, -1.0)
            for i, (s, t) in enumerate(self.BLK):
                ent[(i, i)] = -1j * (z[s] * sp.kron(self.I, K) - z[t] * sp.kron(K.T, self.I))
            self._cache[key] = (self.base + self._blockmat(ent)).tocsc()
        return self._cache[key]

    def pulse_L(self, U, dur):
        Hq = 1j * logm(U) / dur
        key = ('p',) + tuple(np.round(Hq.ravel(), 12))
        if key not in self._cache:
            ent = {}
            for i, (s, t) in enumerate(self.BLK):
                for j, (u, w) in enumerate(self.BLK):
                    # (d rho/dt)_st = -i sum_u (H[s,u] rho_ut - rho_su H[u,t])
                    c = 0
                    if w == t:
                        c += -1j * Hq[s, u]
                    if u == s:
                        c += 1j * Hq[w, t]
                    if c != 0:
                        ent[(i, j)] = c * self.II
            self._cache[key] = (self.base + self._blockmat(ent)).tocsc()
        return self._cache[key]

    def idle_L(self):
        if 'idle' not in self._cache:
            self._cache['idle'] = self.base.tocsc()
        return self._cache['idle']

    # state helpers
    def vec(self, blocks):
        return np.concatenate([blocks[s][t].reshape(-1, order='F') for s, t in self.BLK])

    def blocks(self, v):
        N = self.N
        out = [[None, None], [None, None]]
        for i, (s, t) in enumerate(self.BLK):
            out[s][t] = v[i * N * N:(i + 1) * N * N].reshape(N, N, order='F')
        return out

    def initial(self, rho_cav):
        z = np.zeros_like(rho_cav)
        return self.vec([[rho_cav, z], [z, z]])

    def apply(self, v, ev):
        if ev['kind'] == 'rot':
            if ev['dur'] <= 0:
                b = self.blocks(v)
                U = ev['U']
                nb = [[sum(U[s, u] * b[u][w] * np.conj(U[t, w]) for u in range(2) for w in range(2)) for t in range(2)]
                      for s in range(2)]
                return self.vec(nb)
            return expm_multiply(self.pulse_L(ev['U'], ev['dur']) * ev['dur'], v)
        if ev['kind'] == 'force':
            vel = np.asarray(ev['disp'], float) / ev['dur']
            return expm_multiply(self.force_L(vel) * ev['dur'], v)
        if ev['kind'] == 'idle':
            return expm_multiply(self.idle_L() * ev['dur'], v)
        raise ValueError(ev['kind'])

    def reset(self, v, pg, pe, dur, kappa, keep_failures=True):
        """Per-level reset with cavity loss over its duration.  keep_failures: the failure branch stays in the state
        (transmon in e); otherwise it is discarded (block boundary).  Returns (state vector, discarded trace)."""
        b = self.blocks(v)
        eta = math.exp(-kappa * dur)
        rg, re = loss(b[0][0], eta), loss(b[1][1], eta)
        z = np.zeros_like(rg)
        kept = (1 - pg) * rg + (1 - pe) * re
        fail = pg * rg + pe * re
        if keep_failures:
            return self.vec([[kept, z], [z, fail]]), 0.0
        return self.vec([[kept, z], [z, z]]), float(np.real(np.trace(fail)))

    def qubit_state(self, v):
        b = self.blocks(v)
        return np.array([[np.trace(b[s][t]) for t in range(2)] for s in range(2)])

    def cavity(self, v):
        b = self.blocks(v)
        return b[0][0] + b[1][1]

    def photons(self, v):
        b = self.blocks(v)
        n = np.arange(self.N)
        return float(np.real(np.sum(n * (np.diag(b[0][0]) + np.diag(b[1][1])))))


def coherent_events(p):
    """Native events of one coherent factory (physical echo pulses), from the optimizer's
    parameters [r, offset, (theta, phi, d, k) x D]: seed, gate events, unconditional offset (d along q)."""
    p = np.asarray(p, float)
    r, off = p[0], p[1]
    ev = []
    for theta, phi, d, k in p[2:].reshape(-1, 4):
        ax = math.cos(phi) * SX + math.sin(phi) * SY
        U = math.cos(theta / 2) * np.eye(2) - 1j * math.sin(theta / 2) * ax
        if abs(theta) > 1e-14:
            ev.append(dict(kind='rot', U=U, dur=abs(theta) / math.pi * PI_TIME))
        size = math.hypot(d, k)
        if size < 1e-13:
            continue
        disp = np.array([d, k])
        ev += [dict(kind='force', disp=disp / 2, dur=size / (2 * SQPI)),
               dict(kind='rot', U=rx(math.pi), dur=PI_TIME),
               dict(kind='force', disp=-disp / 2, dur=size / (2 * SQPI)),
               dict(kind='rot', U=rx(math.pi), dur=PI_TIME)]
    return dict(seed_r=r, seed_dir='q', events=ev, offset=np.array([off, 0.0]), offset_dur=abs(off) / (10 * math.sqrt(2)))


def prereset_rotation(qubit_rho):
    """Rotation (about an axis in the x-y plane) that maximizes P(g) for the given ancilla state, and its angle."""
    r = SB.best_prereset_rotation(qubit_rho)
    rho = np.asarray(qubit_rho) / np.real(np.trace(qubit_rho))
    bx, by = 2 * np.real(rho[0, 1]), -2 * np.imag(rho[0, 1])
    ang = r['angle']
    if ang < 1e-12:
        return np.eye(2, dtype=complex), 0.0
    # rotate the Bloch vector (bx, by, bz) onto +z: axis n = (b x z)/|b x z| = (by, -bx, 0)/|.|
    nrm = math.hypot(bx, by)
    nx, ny = by / nrm, -bx / nrm
    U = expm(-0.5j * ang * (nx * SX + ny * SY))
    return U, ang


def _seed_wait_loss(V, model, seed_wait):
    """Seed covariance after its wait before the factory (seeds-first schedule): native cavity loss over
    seed_wait['native_us'] (the whole wait) and the squeeze excess of the waiting cavities (model.kappa_sq_wait, nonzero
    only for seed_pump = 'all') over seed_wait['pumped_us'] (the part of the wait spent while later seeds are squeezed).
    seed_wait None: no wait (interleaved schedule), V unchanged."""
    if seed_wait is None:
        return V
    eta = math.exp(-model.kappa * seed_wait['native_us'] - model.kappa_sq_wait * seed_wait['pumped_us'])
    return loss_cov(V, eta)


def run_coherent_factory(p, model, N, reset_dur=None, prereset=True, seed_wait=None):
    """Seed + D rounds + offset + pre-reset rotation + block-boundary reset.  Returns dict with the kept cavity state
    (subnormalized), discarded trace, durations, P(e) before the reset and photon peaks (gate endpoints).
    seed_wait: None, or dict(native_us, pumped_us) of the seed's wait before the factory (_seed_wait_loss).
    pe_before_reset (= pe_before_reset_noisy_postrot): transmon P(e) of the noisy state after the pre-reset rotation,
    immediately before the block-boundary reset."""
    spec = coherent_events(p)
    fl = FactoryLindblad(N, model)
    V, _ = gaussian_cov_after_squeeze_loss(0.5 * np.eye(2), 'q', spec['seed_r'], SQ_RATE, model.kappa + model.kappa_sq)
    V = _seed_wait_loss(V, model, seed_wait)
    v = fl.initial(gaussian_state(V, N))
    peaks = [fl.photons(v)]
    for ev in spec['events']:
        v = fl.apply(v, ev)
        peaks.append(fl.photons(v))
    if spec['offset_dur'] > 0:
        v = _offset(fl, v, spec)
        peaks.append(fl.photons(v))
    U, ang = noiseless_prereset(p, N) if prereset else (np.eye(2), 0.0)
    if ang > 0:
        v = fl.apply(v, dict(kind='rot', U=U, dur=ang / math.pi * PI_TIME))
    qs = fl.qubit_state(v)
    pe_before = float(np.real(qs[1, 1] / np.trace(qs)))
    rd = model.reset_us if reset_dur is None else reset_dur
    v, disc = fl.reset(v, model.pg, model.pe, rd, model.kappa, keep_failures=False)
    t_gates = sum(e['dur'] for e in spec['events']) + spec['offset_dur'] + ang / math.pi * PI_TIME
    return dict(rho=fl.blocks(v)[0][0], discarded=disc, seed_us=spec['seed_r'] / SQ_RATE, gates_us=t_gates, reset_us=rd,
                pe_before_reset=pe_before, prereset_angle=ang, peak_photons=max(peaks),
                pe_before_reset_noisy_postrot=pe_before, seed_wait=seed_wait)


def coherent_timing(p, model, N, reset_dur=None, prereset=True):
    """Durations of a coherent factory (as run_coherent_factory reports them) without running it."""
    spec = coherent_events(p)
    U, ang = noiseless_prereset(p, N) if prereset else (np.eye(2), 0.0)
    t_gates = sum(e['dur'] for e in spec['events']) + spec['offset_dur'] + ang / math.pi * PI_TIME
    return dict(seed_us=spec['seed_r'] / SQ_RATE, gates_us=t_gates,
                reset_us=model.reset_us if reset_dur is None else reset_dur)


def coherent_factory(p, prereset=True):
    """run_route factory callable f(model, N, reset_dur, seed_wait=None) of one coherent factory; f.timing gives its
    durations without a run (used by the seeds-first schedule to place the seed waits)."""
    def f(model, N, reset_dur=None, seed_wait=None):
        return run_coherent_factory(p, model, N, reset_dur, prereset=prereset, seed_wait=seed_wait)
    f.timing = lambda model, N, reset_dur=None: coherent_timing(p, model, N, reset_dur, prereset)
    return f


def _offset(fl, v, spec):
    """Unconditional displacement (d along q) with loss over its duration: a force acting on both branches alike,
    written as two pulses-free segments (sigma_z-independent generator)."""
    d = spec['offset']
    dur = spec['offset_dur']
    vel = d / dur
    K = -(vel[1] * fl.q - vel[0] * fl.p)
    ent = {}
    for i, (s, t) in enumerate(fl.BLK):
        ent[(i, i)] = -1j * (sp.kron(fl.I, K) - sp.kron(K.T, fl.I))
    L = (fl.base + fl._blockmat(ent)).tocsc()
    return expm_multiply(L * dur, v)
_PRE = {}


def noiseless_prereset(p, N):
    """Pre-reset rotation of a coherent factory from its noiseless run (design step, free noiselessly)."""
    key = (tuple(np.round(np.asarray(p, float), 12)), N)
    if key not in _PRE:
        from tier1_params import Tier1
        quiet = Tier1(device='noiseless', T1q=math.inf, T2Eq=math.inf, nth=0.0, T1c=math.inf, reset_us=0.0, p_g=0.0,
                      p_e=0.0, transmon_relax=False, thermal_in_gates=False, dephasing=False, pump_loss=False,
                      reset_failure=False, idle_discard=False, initial_reset=False, terminal_reset=False,
                      cavity_loss=False)
        spec = coherent_events(p)
        fl = FactoryLindblad(N, quiet)
        V, _ = gaussian_cov_after_squeeze_loss(0.5 * np.eye(2), 'q', spec['seed_r'], SQ_RATE, 0.0)
        v = fl.initial(gaussian_state(V, N))
        for ev in spec['events']:
            v = fl.apply(v, ev)
        _PRE[key] = prereset_rotation(fl.qubit_state(v))
    return _PRE[key]


def encoder_noise_t1(model, nq=40):
    """engine_A.encoder_noise with the mode-uniform, segment-dependent rate kappa(t) = kappa + pump excess
    (beam splitter: rotation segments; squeezer: squeeze segments).  Delegates to encoder_compilation.loss_channel: the
    canonical segment list (equal to engine_A.encoder_segments(), checked when encoder_compilation is imported), the
    same Gauss-Legendre formula and loop order, so S, Y, c, T and the rates are identical to this function's own code
    at fbc88731 (gate P8 part (ii) keeps a frozen copy of that code).  Returns dict(S, Y, c, T, segment_rates,
    segment_durations, fingerprint); run_route records the fingerprint of the compilation."""
    return EC.loss_channel(model, nq=nq)
Y_FACTORS = ('eigh', 'cholesky')


def _y_factor(Y, y_factor='eigh'):
    """Square-root factor of the encoder noise covariance Y for the samples xi = tr z (z standard normal, dim entries).
    'eigh': eigenvectors scaled by sqrt(eigenvalue), directions with eigenvalue <= 1e-14 dropped.
      Y has a 4-fold degenerate eigenvalue, so the eigenvectors inside it, and with them the samples, depend on the
      LAPACK build (laptop and VM differ within the sampling error).
    'cholesky': the lower Cholesky factor (unique, so the samples do not depend on the build) when Y is positive
      definite (every eigenvalue > 1e-14); otherwise the eigh factor (Y = 0: dim 0, no sampling).
    Returns (tr, dim, used) with used the factor actually applied."""
    if y_factor not in Y_FACTORS:
        raise ValueError(f'y_factor {y_factor!r} not in {Y_FACTORS}')
    if y_factor == 'cholesky' and np.linalg.eigvalsh(Y).min() > 1e-14:
        try:
            return np.linalg.cholesky(Y), Y.shape[0], 'cholesky'
        except np.linalg.LinAlgError:
            pass
    w, Uy = np.linalg.eigh(Y)
    good = w > 1e-14
    tr = Uy[:, good] * np.sqrt(w[good])
    dim = int(good.sum())
    if dim == 0:
        used = 'none (Y = 0, no sampling)'
    else:
        used = 'eigh' if y_factor == 'eigh' else 'eigh (Cholesky fallback: Y not positive definite)'
    return tr, dim, used


def F_strict(rhos, enc, K, eps=EPS10, log2=7, blocks=6, seed=4242, half=20.0, h=0.05, y_factor='eigh'):
    """encoder_loss12._sum_strict_block with a given encoder channel: F for normalized inputs, block mean and error.
    seed: scrambled-Sobol seed of block 0 (block b uses seed + b); y_factor: see _y_factor."""
    S, Y, c = enc['S'], enc['Y'], enc['c']
    Sinv = np.linalg.inv(S)
    con = engine_A.Contractor(K, K, half, h, c=c, eps=eps)
    fd = fastdisp(K, 160)
    tr, dim, _ = _y_factor(Y, y_factor)
    res = []
    for bl in range(blocks):
        xis = ndtri(qmc.Sobol(dim, scramble=True, seed=seed + bl).random_base2(log2)) @ tr.T if dim else np.zeros((1, 8))
        acc = np.zeros(2, complex)
        for xi in xis:
            zeta = Sinv @ xi
            rz = {}
            for m in range(4):
                D = fd(np.array([zeta[m], zeta[m + 4]]))
                rz[m] = D @ rhos[m] @ D.conj().T
            g0, gl = con.grids(rz)
            Fv = 0.0
            for (a, b) in ((0, 0), (1, 1), (0, 1)):
                vv = con.contract(con.Th[(a, b)], [con.Tl[(a, b)]] * 3, g0, gl)
                Fv = Fv + (vv if a == b else 2 * vv.real)
            trv = con.contract(np.eye(len(con.p)), [con.Il] * 3, g0, gl)
            acc += np.array([Fv / con.norm, trv])
        res.append((acc / len(xis)).real)
    bm = np.array(res)
    se = bm.std(0, ddof=1) / math.sqrt(len(bm)) if len(bm) > 1 else np.zeros(2)
    return float(bm[:, 0].mean()), float(se[0]), float(bm[:, 1].mean())


def group_strict(rhos, enc, K, log2=6, blocks=4, Kser=31, xmax=24.0, h=0.04, seed=4242, y_factor='eigh'):
    """a_group.group_values with a given encoder channel: F_4, X part and <Z^4> for normalized inputs, and every one
    of the 16 group elements (parity4.NAMES; mean over blocks of the real part, the identity taken as 1 as in F_4, so
    F_4 is the mean of the 16 and the X part the mean of the 8 with z = 0; identity_computed: the evaluated identity).
    seed: scrambled-Sobol seed of block 0 (block b uses seed + b); y_factor: see _y_factor."""
    S, Y, c = enc['S'], enc['Y'], enc['c']
    Sinv = np.linalg.inv(S)
    cl = c * math.sqrt(math.pi)
    cg = ChiGrid(K, cl, Kser, xmax, h)
    fd = fastdisp(K, 160)
    tr, dim, _ = _y_factor(Y, y_factor)
    bm = []
    for b in range(blocks):
        xis = ndtri(qmc.Sobol(dim, scramble=True, seed=seed + b).random_base2(log2)) @ tr.T if dim else np.zeros((1, 8))
        out = []
        for xi in xis:
            zeta = Sinv @ xi
            chis = {}
            for m in range(4):
                X = rhos[m]
                r = np.array([zeta[m], zeta[m + 4]])
                if np.any(r != 0):
                    D = fd(r)
                    X = D @ X @ D.conj().T
                chis[m] = cg.chi(X[None, None])
            out.append(all_group_values(chis, Kser, cg.Um, cg.Vm))
        bm.append(np.array(out).mean(0))
    blk = [summarize_group(dict(zip(NAMES, row))) for row in bm]
    F4 = np.array([x['F4'] for x in blk])
    X = np.array([x['Xpart'] for x in blk])
    Z = np.array([x['ZZZZ'] for x in blk])
    se = lambda a: float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0  # noqa: E731
    E = np.array(bm)                                       # (blocks, 16) block means of every group element
    elements = {nm: (1.0 if nm == TRIVIAL else float(E[:, i].real.mean())) for i, nm in enumerate(NAMES)}
    elements_se = {nm: (0.0 if nm == TRIVIAL else se(E[:, i].real)) for i, nm in enumerate(NAMES)}
    elements_imag = {nm: float(E[:, i].imag.mean()) for i, nm in enumerate(NAMES)}
    return dict(F4=float(F4.mean()), F4_se=se(F4), Xpart=float(X.mean()), Xpart_se=se(X), ZZZZ=float(Z.mean()),
                ZZZZ_se=se(Z), elements=elements, elements_se=elements_se, elements_imag=elements_imag,
                identity_computed=float(E[:, NAMES.index(TRIVIAL)].real.mean()))
SCHEDULES = ('interleaved', 'seeds_first')


def route_timeline(timing, model, schedule='interleaved', order=(0, 1, 2, 3)):
    """Timeline of the serial schedule (module docstring) from the factories' durations: timing[m] = dict(seed_us,
    gates_us, reset_us) of cavity m (a factory output dict serves).  Time zero is the start of the initial reset.
    Returns dict(t_enc_start, t_seed_total, done[m] = end of factory m's block-boundary reset, seed_native_us[m] = wait
    of seed m from the end of its squeeze to the start of its factory, seed_pumped_us[m] = the part of that wait spent
    while later seeds are squeezed (both zero when interleaved), output_pumped_us[m] = the part of output m's wait for
    the encoder spent while later seeds are squeezed (zero when seeds first))."""
    if schedule not in SCHEDULES:
        raise ValueError(f'schedule {schedule!r} not in {SCHEDULES}')
    t = model.reset_us if model.initial_reset else 0.0
    t_seed_total = 0.0
    for m in range(4):
        t_seed_total += timing[m]['seed_us']
    done = [0.0] * 4
    seed_native, seed_pumped, out_pumped = [0.0] * 4, [0.0] * 4, [0.0] * 4
    if schedule == 'interleaved':
        for pos, m in enumerate(order):
            o = timing[m]
            t += o['seed_us']
            for i in order[:pos]:
                out_pumped[i] += o['seed_us']
            t += o['gates_us'] + o['reset_us']
            done[m] = t
    else:
        seed_end = [0.0] * 4
        for m in order:
            t += timing[m]['seed_us']
            seed_end[m] = t
        t_seeds = t
        for m in order:
            seed_native[m] = t - seed_end[m]
            seed_pumped[m] = t_seeds - seed_end[m]
            t += timing[m]['gates_us'] + timing[m]['reset_us']
            done[m] = t
    return dict(t_enc_start=t, t_seed_total=t_seed_total, done=done, seed_native_us=seed_native,
                seed_pumped_us=seed_pumped, output_pumped_us=out_pumped)


def _factory_timing(f, model, N, reset_dur):
    """Durations of a factory callable: f.timing when it has one (coherent_factory, sbs_factory), else from a run
    without seed wait (the durations do not depend on the seed's wait)."""
    tm = getattr(f, 'timing', None)
    o = tm(model, N, reset_dur) if tm is not None else f(model, N, reset_dur)
    return dict(seed_us=o['seed_us'], gates_us=o['gates_us'], reset_us=o['reset_us'])


def run_route(factories, model, N, Kenc=None, log2=7, blocks=6, group=True, group_log2=6, group_blocks=4,
              schedule='interleaved', order=(0, 1, 2, 3), enc=None, sobol_seed=4242, y_factor='eigh'):
    """factories: list of 4 callables f(model, N, reset_dur, seed_wait=None) -> factory dict (cavity m = list index).
    schedule 'interleaved': initial reset; for each cavity in `order`: seed squeeze (pumped,
    transmon idle in g), factory, pre-reset rotation, reset (block boundary); then the routed SUM encoder (pumped,
    transmon idle in g).  The factories are called as f(model, N, reset_dur).
    schedule 'seeds_first': initial reset; the four seed squeezes in `order` (transmon idle in g); the factories back
    to back in the same order, each called with seed_wait = dict(native_us, pumped_us) (its seed's wait, see
    _seed_wait_loss); then the encoder.  Every finished output waits for the encoder under native loss.  With order
    (0, 1, 2, 3) this is the reduced protocol's schedule; any other order (e.g. 1230) is a SUM-only order variation
    (the reduced protocol has no order choice, so selecting the better SUM order is a conservative asymmetry).
    Idle windows: the seed squeezes and the encoder in both schedules.
    enc: encoder channel dict (S, Y, c, T; optional kind, segment_rates, fingerprint) replacing encoder_noise_t1(model).
    sobol_seed: scrambled-Sobol seed of block 0 for F and F_4 (block b uses sobol_seed + b); y_factor: see _y_factor.
    The default call (interleaved, order 0123, enc None, sobol_seed 4242, y_factor 'eigh') is the stored rows' run."""
    t0 = time.time()
    order = tuple(int(m) for m in order)
    if sorted(order) != [0, 1, 2, 3]:
        raise ValueError(f'order {order} is not a permutation of the cavities 0-3')
    if schedule not in SCHEDULES:
        raise ValueError(f'schedule {schedule!r} not in {SCHEDULES}')
    # the reset ending the last factory is the reset before the encoder (switched off only in the P1 schedule)
    rds = [None if m != order[-1] or model.terminal_reset else 0.0 for m in range(4)]
    if schedule == 'interleaved':
        outs = [f(model, N, rds[j]) for j, f in enumerate(factories)]
        tl = route_timeline(outs, model, schedule, order)
    else:
        planned = route_timeline([_factory_timing(f, model, N, rds[j]) for j, f in enumerate(factories)], model,
                                 schedule, order)
        outs = [f(model, N, rds[j], seed_wait=dict(native_us=planned['seed_native_us'][j],
                                                   pumped_us=planned['seed_pumped_us'][j]))
                for j, f in enumerate(factories)]
        tl = route_timeline(outs, model, schedule, order)
        drift = max(abs(a - b) for key in ('seed_native_us', 'seed_pumped_us', 'done')
                    for a, b in zip(tl[key], planned[key]))
        if drift > 1e-9:
            raise RuntimeError(f'factory durations differ from their timing by {drift:.3e} us')
    t_factories = time.time() - t0
    t_enc_start, t_seed_total, done, pumped_after = tl['t_enc_start'], tl['t_seed_total'], tl['done'], \
        tl['output_pumped_us']
    rhos, W, W_explicit, waits = [], 1.0, 1.0, []
    for j, o in enumerate(outs):
        wait = t_enc_start - done[j]
        waits.append(wait)
        eta = math.exp(-model.kappa * wait - model.kappa_sq_wait * pumped_after[j])
        r = loss(o['rho'], eta)
        tr = float(np.real(np.trace(r)))
        rhos.append(r / tr)
        W *= tr
        kt = float(np.real(np.trace(o['rho'])))
        W_explicit *= 1 - o['discarded'] / (kt + o['discarded'])      # relative discard of the block-boundary reset
    enc_kind = 'headline' if enc is None else enc.get('kind', 'override')
    if enc is None:
        enc = encoder_noise_t1(model)
    T_enc = enc['T']
    P_init = model.initial_reset_discard()
    idle = math.exp(-model.gup_idle * (t_seed_total + T_enc))
    W_total = (1 - P_init) * idle * W                    # actual kept weight (includes the seeds' truncation deficit)
    W_expl = (1 - P_init) * idle * W_explicit            # kept weight from the explicit discards only
    K = Kenc or N
    rhosK = [_fit(r, K) for r in rhos]
    t1 = time.time()
    F, F_se, trv = F_strict(rhosK, enc, K, log2=log2, blocks=blocks, seed=sobol_seed, y_factor=y_factor)
    t_F = time.time() - t1
    out = dict(F_cond=F, F_cond_se=F_se, trace_check=trv, W=W_total, P=1 - W_expl, truncation_deficit=W_expl - W_total,
               time_us=t_enc_start + T_enc,
               encoder=dict(T=T_enc, c=enc['c'], segment_rates=enc.get('segment_rates'), kind=enc_kind,
                            fingerprint=enc.get('fingerprint')))
    # P parts: the factories' block-boundary resets (product of their kept traces; cavity loss is trace preserving),
    # the initial reset and the idle windows; they add up to P = 1 - W_total
    kept = [float(np.real(np.trace(o['rho']))) for o in outs]
    out['P_parts'] = dict(initial_reset=P_init, idle_windows=(1 - P_init) * (1 - idle),
                          factory_resets=(1 - P_init) * idle * (1 - W_explicit))
    out['factories'] = [dict(kept_trace=kept[j], discarded=outs[j]['discarded'], seed_us=outs[j]['seed_us'],
                             gates_us=outs[j]['gates_us'], pe_before_reset=outs[j]['pe_before_reset'],
                             peak_photons=outs[j]['peak_photons'],
                             pe_before_reset_noisy_postrot=outs[j].get('pe_before_reset_noisy_postrot',
                                                                       outs[j]['pe_before_reset']))
                        for j in range(4)]
    out['F'] = [W_total * F, W_total * F + out['P']]
    t1 = time.time()
    if group:
        g = group_strict(rhosK, enc, K, log2=group_log2, blocks=group_blocks, seed=sobol_seed, y_factor=y_factor)
        out['group_cond'] = g
        out['F4'] = [W_total * g['F4'], W_total * g['F4'] + out['P']]
        out['ZZZZ'] = [W_total * g['ZZZZ'] - out['P'], W_total * g['ZZZZ'] + out['P']]
        out['Xpart'] = [W_total * g['Xpart'] - out['P'], W_total * g['Xpart'] + out['P']]
        out['group_elements_cond'] = g['elements']
        out['group_elements_cond_se'] = g['elements_se']
    out.update(schedule=schedule, order=list(order), seed_waits_us=tl['seed_native_us'],
               seed_waits_pumped_us=tl['seed_pumped_us'], output_waits_us=waits, output_waits_pumped_us=pumped_after,
               sobol_seed=sobol_seed, y_factor=y_factor, y_factor_used=_y_factor(enc['Y'], y_factor)[2],
               sampling=dict(F=[log2, blocks], F4=[group_log2, group_blocks] if group else None),
               seconds=dict(factories=t_factories, F=t_F, F4=time.time() - t1 if group else 0.0))
    out['wall_s'] = time.time() - t0
    return out


def _fit(rho, K):
    n = rho.shape[0]
    if K == n:
        return rho
    if K < n:
        return rho[:K, :K]
    out = np.zeros((K, K), complex)
    out[:n, :n] = rho
    return out
