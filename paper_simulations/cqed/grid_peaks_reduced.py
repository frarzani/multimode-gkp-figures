"""Noisy characteristic functions of collective quadratures."""

import math
import multiprocessing as mp
import time
import numpy as np
import am_lib as AL
import am_pipeline as AP
from am_lib import TH, TS, A, E, PN, loss, gaussian_state, log
SQ = math.sqrt(math.pi)
PERIOD = 40.0                        # Fourier period of y = d.x / sqrt(pi) (as for the SUM-route curves)
NB = 31                              # largest odd harmonic of the binned Paulis built from exponentials
DESIGN = 'amom_resets_N3sched'       # 'best with resets within Sec. VII N=3 schedule (<= 74.6 us Yale)'
LABELS = ['p1+p2', 'p3+p4', '-q1+q2+q3+q4', 'p1+p3', 'q1+q2+q3+q4']
D_SPEC = [[('p', 1), ('p', 1), None, None],
          [None, None, ('p', 1), ('p', 1)],
          [('q', -1), ('q', 1), ('q', 1), ('q', 1)],
          [('p', 1), None, ('p', 1), None],
          [('q', 1), ('q', 1), ('q', 1), ('q', 1)]]
ND = len(D_SPEC)
S_INDEX = 4                          # the imposed check s = q1 + q2 + q3 + q4
B_SPEC = [['p', 'p', None, None], [None, None, 'p', 'p'], ['q', 'q', 'q', 'q'], ['p', None, 'p', None]]
ENGINE_KEYS = ['X12', 'X34', 'ZZZZ', 'X13']        # the same generators among the engine's 16 group elements


def frequencies(K, period=PERIOD):
    return np.arange(K + 1) * 2 * np.pi / (period * SQ)


def exp_operators(N, freqs, step=0.02, half=28.0):
    """Fock matrices <m|O|n>, m, n < N, of exp(+-i f q), exp(+-i f p) for f in freqs, and of the binned Paulis
    sgn cos(sqrt(pi) q), sgn cos(sqrt(pi) p) summed from exp(i n sqrt(pi) x), n odd, |n| <= NB.  Matrix elements by
    trapezoidal quadrature of Hermite functions (spectrally accurate at this step); exp(i f p) = R^dag exp(i f q) R with
    R = diag((-i)^n).  Returns EX[t] (2K, N, N): rows k < K are +f_{k+1}, rows K + k are -f_{k+1}; B[t] (N, N)."""
    x = np.arange(-half, half + step / 2, step)
    H = PN._hermite(N - 1, x)                                           # (N, Nx), real
    ph = (-1j) ** np.arange(N)
    K = len(freqs)
    EX = {t: np.empty((2 * K, N, N), complex) for t in 'qp'}
    for i, f in enumerate(freqs):
        Z = ((H * np.cos(f * x)) @ H.T + 1j * ((H * np.sin(f * x)) @ H.T)) * step     # exp(i f q)
        Zc = Z.conj()                                                     # exp(-i f q) (H real)
        EX['q'][i], EX['q'][K + i] = Z, Zc
        EX['p'][i] = ph.conj()[:, None] * Z * ph[None, :]
        EX['p'][K + i] = ph.conj()[:, None] * Zc * ph[None, :]
    odd = np.arange(-NB, NB + 1, 2)
    cn = 2 * np.sin(np.pi * odd / 2) / (np.pi * odd)
    bfun = np.real(np.exp(1j * np.outer(x, odd) * SQ) @ cn)               # truncated sgn cos(sqrt(pi) x) on the grid
    Bq = (H * bfun) @ H.T * step
    B = {'q': Bq.astype(complex), 'p': ph.conj()[:, None] * Bq * ph[None, :]}
    return EX, B


def displacement_q(N, f):
    """Fock matrix <m|exp(i f q)|n>, m, n < N, from the Laguerre formula: exp(i f q) = D(alpha), alpha = i f / sqrt 2
    (q = (a + a^dag) / sqrt 2), <m|D|n> = sqrt(n!/m!) alpha^(m-n) exp(-|alpha|^2/2) L_n^(m-n)(|alpha|^2) for m >= n and
    <m|D|n> = sqrt(m!/n!) (-alpha*)^(n-m) exp(-|alpha|^2/2) L_m^(n-m)(|alpha|^2) for m < n.  Independent of the
    Hermite-function quadrature of exp_operators."""
    from scipy.special import eval_genlaguerre, gammaln
    al = 1j * f / math.sqrt(2.0)
    x = abs(al) ** 2
    D = np.zeros((N, N), complex)
    for m in range(N):
        for n in range(N):
            lo, hi = min(m, n), max(m, n)
            k = hi - lo
            mag = math.exp(0.5 * (gammaln(lo + 1) - gammaln(hi + 1)) + (k * math.log(abs(al)) if k else 0.0) - x / 2)
            ph = (al / abs(al)) ** k if m >= n else (-np.conj(al) / abs(al)) ** k
            D[m, n] = mag * ph * eval_genlaguerre(lo, k, x)
    return D


class DensityStage(AL.CheckStage):
    """am_lib.CheckStage with the characteristic functions of the collective quadratures as extra observables, and the
    direct expectation of exp(i sqrt(pi) s), s = q1 + q2 + q3 + q4, through the operator path."""

    def __init__(self, *args, K=200, **kw):
        super().__init__(*args, **kw)
        assert self.ops == 'fock' and self.kick == 3 and self.lab == [0, 1, 2]
        self.K = K
        self.freqs = frequencies(K)[1:]
        t0 = time.time()
        EXk, Bk = exp_operators(self.Nk, self.freqs)
        EXp, Bp = exp_operators(self.Np, self.freqs)
        # exp(+-i sqrt(pi) q) from the Laguerre formula (pivot: Nk, label cavities: Np); 'Dzd' is the adjoint
        Dk, Dp = displacement_q(self.Nk, SQ), displacement_q(self.Np, SQ)
        self.DZk = {'Dz': Dk, 'Dzd': Dk.conj().T}
        self.DZp = {'Dz': Dp, 'Dzd': Dp.conj().T}
        k_half = int(round(PERIOD / 2))
        assert abs(self.freqs[k_half - 1] - SQ) < 1e-12
        self.dz_vs_table = float(max(np.max(np.abs(Dk - EXk['q'][k_half - 1])), np.max(np.abs(Dp - EXp['q'][k_half - 1]))))
        # pivot cavity: Tr[X O] = X.ravel() . O^T.ravel()
        self.EXk_T = {t: np.ascontiguousarray(EXk[t].transpose(0, 2, 1).reshape(2 * K, -1).T) for t in 'qp'}
        self.Bk_T = {t: np.ascontiguousarray(Bk[t].T.ravel()) for t in 'qp'}
        # label cavities: Tr[O M] = O.ravel() . M^T.ravel()
        self.EXp_f = {t: np.ascontiguousarray(EXp[t].reshape(2 * K, -1)) for t in 'qp'}
        self.Bp_f = {t: np.ascontiguousarray(Bp[t].ravel()) for t in 'qp'}
        self.op_build_s = time.time() - t0

    # ---------------------------------------------------------------------------------------------- label factors
    def label_factors(self, j, pairs, durs, fev):
        """am_lib.CheckStage.label_factors (same maps and cache keys), returning per pair (GF, GT, GX, GB, GD): GX[c][t]
        (2K,) and GB[c][t] the factors of the exponentials and of the binned Paulis built from them, GD[c][op] the
        factors of exp(+-i sqrt(pi) q) from the Laguerre matrices."""
        labels = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
        li = {l: i for i, l in enumerate(labels)}
        dd = list(durs) + ([self.T_term] if self.T_term > 0 else [])
        VL, profs = self._profiles(j, labels, dd, fev)
        cache = self.fac_cache[j]
        need = [p for p in pairs if (profs[li[p[0]]], profs[li[p[1]]]) not in cache]
        out = {}
        if need:
            pr = AL.window_params(np.array(dd), VL, VL, self.kappa)
            A_, B_, Ef, Ff, W0 = pr['A'], pr['B'], pr['E'], pr['F'], pr['W0']
            go, h = self.go, self.h
            for (lk, lb) in need:
                P, Q = li[lk], li[lb]
                u = A_[P] + B_[Q]
                wv = -(Ef[P] + Ff[Q])
                ph = W0[P, Q] * np.exp(-0.5j * (PN.omega2(A_[P], B_[Q]) + PN.omega2(Ff[Q], Ef[P])))
                Ua = go.Dbatch(-np.conj(u)[None, :], self.fg)[:, 0, :]
                Va = go.Dbatch(wv[None, :], self.fg)[:, 0, :]
                gf, gt, gx, gb, gd = [], [], [], [], []
                for (Lc, Rc), (fL, fR) in zip(self.label_cols[j], self.fcols[j]):
                    if Lc.shape[1] == 0:
                        gf.append(np.zeros((2, 2), complex))
                        gt.append({op: 0j for op in AL.OPS})
                        gx.append({t: np.zeros(2 * self.K, complex) for t in 'qp'})
                        gb.append({t: 0j for t in 'qp'})
                        gd.append({op: 0j for op in self.DZp})
                        continue
                    left = (Ua.conj().T @ Lc) * h
                    right = (Rc.conj().T @ Va) * h
                    gf.append(ph * (left @ right))
                    Du = go.Dbatch(u[None, :], fL)[:, 0, :]
                    Dw = go.Dbatch(-np.conj(wv)[None, :], fR)[:, 0, :]
                    cu = self.HFp @ Du
                    cw = self.HFp @ Dw
                    M = cu @ cw.conj().T
                    gt.append({op: ph * np.sum(self.OP[op] * M.T) for op in AL.OPS})
                    MT = np.ascontiguousarray(M.T).ravel()
                    gx.append({t: ph * (self.EXp_f[t] @ MT) for t in 'qp'})
                    gb.append({t: ph * (self.Bp_f[t] @ MT) for t in 'qp'})
                    gd.append({op: ph * np.sum(self.DZp[op] * M.T) for op in self.DZp})
                cache[(profs[P], profs[Q])] = (gf, gt, gx, gb, gd)
        for (lk, lb) in pairs:
            out[(lk, lb)] = cache[(profs[li[lk]], profs[li[lb]])]
        return out

    # ---------------------------------------------------------------------------------------------- one history
    def history(self, w, jumps, group=True):
        """am_lib.CheckStage.history plus 'chi' (ND, K), 'binned' (4,) and 'zdirect' (<exp(i sqrt(pi) s)> through the
        operator path), unweighted and not normalized."""
        ngrp = 1 + max(c[3] for c in self.combos)
        K = self.K
        ev, _ = TH.variant(self.events, jumps, self.model)
        ev = AL.merge_rotations(ev)
        keys, R, durs, fev = self.propagate(ev)
        nkey = len(keys)
        if nkey == 0:
            return [dict(F=0.0, trace_K=0.0, trace_D=0.0, trace_U=0.0, keys=0, elements={AL.ename(k): 0.0
                         for k in AL.GROUP}, chi=np.zeros((ND, K), complex), binned=np.zeros(4), zdirect=0j)
                    for _ in range(ngrp)]
        eta = math.exp(-self.kappa * (self.T_term + self._pend))
        X4 = {}
        for cls, (wg, we) in self.wts.items():
            Xc = wg * R[:, :, 0, 0] + we * R[:, :, 1, 1]
            X4[cls] = AL.loss_fast(Xc, eta) if eta < 1 else Xc
        gF = self.gF
        F4f = np.einsum('na,kmnp,pb->kmab', gF.conj(), X4['K'], gF)
        tr = {cls: np.einsum('kmnn->km', X4[cls]) for cls in X4}
        G4 = {op: np.einsum('kmnp,pn->km', X4['K'], self.OF[op]) for op in AL.OPS}
        XK = np.ascontiguousarray(X4['K'])
        nkt = XK.shape[0] * XK.shape[1]
        XKf = XK.reshape(nkt, -1)
        G4x = {t: (XKf @ self.EXk_T[t]).reshape(XK.shape[0], XK.shape[1], 2 * K) for t in 'qp'}
        G4b = {t: (XKf @ self.Bk_T[t]).reshape(XK.shape[0], XK.shape[1]) for t in 'qp'}
        G4d = {op: np.einsum('kmnp,pn->km', X4['K'], self.DZk[op]) for op in self.DZk}
        LF = {}
        for ji, j in enumerate(self.lab):
            pairs = sorted({(k[0][ji], k[1][ji]) for k in keys})
            LF[j] = self.label_factors(j, pairs, durs, fev)
        diag = np.array([k[0] == k[1] for k in keys])
        if not self.mirror:
            diag = np.ones(nkey, bool)
        off = ~diag
        names = [AL.ename(g) for g in AL.GROUP]
        gops = [AL.group_ops(g) for g in AL.GROUP]
        Fk = np.zeros((ngrp, nkey), complex)
        trk = {cls: np.zeros((ngrp, nkey), complex) for cls in tr}
        el = np.zeros((ngrp, len(AL.GROUP), nkey), complex)
        eld = np.zeros((ngrp, len(AL.GROUP), nkey), complex)
        elx = np.zeros((ngrp, ND, nkey, K), complex)
        eldx = np.zeros((ngrp, ND, nkey, K), complex)
        elb = np.zeros((ngrp, 4, nkey), complex)
        elz = np.zeros((ngrp, nkey), complex)
        elzd = np.zeros((ngrp, nkey), complex)
        nl = len(self.lab)
        sl = {1: slice(0, K), -1: slice(K, 2 * K)}
        for n, (Lk, Lb) in enumerate(keys):
            fac = [LF[j][(Lk[ji], Lb[ji])] for ji, j in enumerate(self.lab)]
            for c in self.combos:
                comp, m, coef, gi = c[0], c[1], c[2], c[3]
                gfs = [fac[ji][0][comp[ji]] for ji in range(nl)]
                gts = [fac[ji][1][comp[ji]] for ji in range(nl)]
                gxs = [fac[ji][2][comp[ji]] for ji in range(nl)]
                gbs = [fac[ji][3][comp[ji]] for ji in range(nl)]
                gds = [fac[ji][4][comp[ji]] for ji in range(nl)]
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
                        vald = coef * G4[AL.DAG[ops[self.kick]]][n, m]
                        for ji, j in enumerate(self.lab):
                            val = val * gts[ji][ops[j]]
                            vald = vald * gts[ji][AL.DAG[ops[j]]]
                        el[gi, q, n] += val
                        eld[gi, q, n] += vald
                # characteristic functions of the collective quadratures (vectors over k)
                for d, spec in enumerate(D_SPEC):
                    s4 = spec[self.kick]
                    if s4 is None:
                        v = coef * G4['I'][n, m] * np.ones(K, complex)
                        vd = v.copy()
                    else:
                        t4, g4 = s4
                        v = coef * G4x[t4][n, m, sl[g4]]
                        vd = coef * G4x[t4][n, m, sl[-g4]]
                    for ji in range(nl):
                        s = spec[self.lab[ji]]
                        if s is None:
                            v = v * gts[ji]['I']
                            vd = vd * gts[ji]['I']
                        else:
                            t, g = s
                            v = v * gxs[ji][t][sl[g]]
                            vd = vd * gxs[ji][t][sl[-g]]
                    elx[gi, d, n] += v
                    eldx[gi, d, n] += vd
                for d, spec in enumerate(B_SPEC):
                    t4 = spec[self.kick]
                    v = coef * (G4['I'][n, m] if t4 is None else G4b[t4][n, m])
                    for ji in range(nl):
                        t = spec[self.lab[ji]]
                        v = v * (gts[ji]['I'] if t is None else gbs[ji][t])
                    elb[gi, d, n] += v
                # <exp(i sqrt(pi) s)> through the operator path (Laguerre matrices); mirror terms with the adjoint
                vz = coef * G4d['Dz'][n, m]
                vzd = coef * G4d['Dzd'][n, m]
                for ji in range(nl):
                    vz = vz * gds[ji]['Dz']
                    vzd = vzd * gds[ji]['Dzd']
                elz[gi, n] += vz
                elzd[gi, n] += vzd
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
            out['chi'] = (elx[gi][:, diag].sum(axis=1) + elx[gi][:, off].sum(axis=1)
                          + np.conj(eldx[gi][:, off].sum(axis=1)))
            out['binned'] = np.real(elb[gi][:, diag].sum(axis=1) + elb[gi][:, off].sum(axis=1)
                                    + np.conj(elb[gi][:, off].sum(axis=1)))
            out['zdirect'] = complex(elz[gi, diag].sum() + elz[gi, off].sum() + np.conj(elzd[gi, off].sum()))
            outs.append(out)
        return outs


def run_density(d, model, opts, verbose=True):
    """am_pipeline.run_pipeline for the schedule with resets, retained group 'all' only, with DensityStage."""
    T0 = time.time()
    assert all(d.resets[:3]), 'schedule with resets only'
    Nh, Nk = opts['Nh'], opts['Nk']
    rng = np.random.default_rng(opts.get('seed', 1))
    grid_a = A.Grid()
    amev = A.ChainEvaluator(grid_a)
    gates = [AL.single_gates(d, j) for j in range(3)]
    ev_single = [AL.single_events(gates[j], d.db13) for j in range(3)]
    pre_single = [TS.prereset_rotation(AL.single_transmon_state(d.single[j], d.vs[j], d.db13, grid_a))
                  for j in range(3)]
    ev_single = [AL.with_prerot(ev_single[j], pre_single[j]) for j in range(3)]
    rhoT4 = AL.four_transmon_state(d, amev)
    pre4 = TS.prereset_rotation(rhoT4)
    ev4 = AL.with_prerot(AL.four_events(AL.four_gates(d)), pre4)
    tl = AP.timeline(d, model, ev_single, False)
    procs = opts.get('procs', 4)
    nqf, nqp, S = opts.get('nqf', 4), opts.get('nqp', 2), opts.get('samples', 100)
    order0 = opts.get('order0', False)
    extra = opts.get('extra', 160)
    rho_seed = [gaussian_state(tl['covs'][j], Nh).astype(complex) for j in range(3)]
    rho0 = np.zeros((3, 2, 2, Nh, Nh), complex)
    for j in range(3):
        rho0[j, 0, 0] = rho_seed[j]
    r01 = AL.single_stage(ev_single[0], rho0, model, Nh, nqf, nqp, 0, rng, procs, order0, extra, False, verbose)
    orders = {o: r01['orders'][o].copy() for o in (0, 1, 2)}
    w2s = []
    if not order0 and S > 0:
        for j in range(3):
            rj = AL.single_stage(ev_single[j], rho0[j:j + 1], model, Nh, nqf, nqp, S, rng, procs, False, extra, False,
                                 verbose, sampled_only=True)
            orders[2][j] = rj['orders'][2][0]
            w2s.append(rj['info'])
    single_info = []
    for j in range(3):
        info = dict(r01['info'])
        if w2s:
            info.update(samples=w2s[j]['samples'], weight_orders_ge2=w2s[j]['weight_orders_ge2'])
        else:
            info.update(samples=0)
        single_info.append(info)
    eta_reset = math.exp(-model.kappa * model.reset_us)
    diag = sum(orders[o] for o in (0, 1, 2))
    cs = AP.class_sums(diag, model)
    cum = {cls: loss(v, eta_reset) for cls, v in cs.items()}
    label_inputs = {j: [loss(cum['K'][j], math.exp(-model.kappa * (tl['t_four'] - tl['done'][j])))] for j in range(3)}
    taus = [np.array([[1, 0], [0, 0]], complex)]
    combos = [((0, 0, 0), 0, 1.0, 0)]
    st = {cls: [float(np.trace(cum[cls][j]).real) for j in range(3)] for cls in ('K', 'D', 'U')}
    t_single = time.time() - T0
    if verbose:
        log(f'   single-mode sequences done [{t_single:.0f}s]')
    x = E.grid(opts.get('pts', 16), opts.get('half', 16))
    tg = E.Target(x)
    rho_k = gaussian_state(tl['covs'][3], Nk).astype(complex)
    stage = DensityStage(ev4, 3, model, x, tg, Nk, rho_k, label_inputs, taus, combos, extra=extra,
                         exact_ops=opts.get('exact_ops', True), Np=opts.get('Np', 180), K=opts.get('K', 200))
    if verbose:
        log(f'   exponential operators built [{stage.op_build_s:.0f}s]')
    hist, hinfo = TH.histories(stage.events, model, nqf, nqp, S, rng, order0_only=order0)
    acc = run_stage(stage, hist, procs, verbose)
    t_stage = time.time() - T0 - t_single
    P_init = model.initial_reset_discard()
    idle = math.exp(-model.gup_idle * tl['t_seed_total'])
    s = (1 - P_init) * idle
    ks, ds, us = st['K'], st['D'], st['U']
    prod_k = ks[0] * ks[1] * ks[2]
    u_stage = acc['trace_U'] / prod_k if prod_k > 0 else 0.0
    disc = [s * ds[0] * us[1] * us[2] * u_stage, s * ks[0] * ds[1] * us[2] * u_stage,
            s * ks[0] * ks[1] * ds[2] * u_stage]
    kept = s * acc['trace_K']
    P = P_init + (1 - P_init) * (1 - idle) + sum(disc) + s * acc['trace_D']
    elements = {k: s * v for k, v in acc['elements'].items()}
    chi_raw = s * acc['chi']
    binned_raw = s * acc['binned']
    zdirect = s * acc['zdirect'] / kept
    cz = TH.z_coefficient(model)
    half = 0.5 if cz >= 0 else 1.0
    seqs = single_info + [dict(hinfo, total=len(hist))]
    u_samp = float(math.sqrt(sum((q['weight_orders_ge2'] * half) ** 2 / max(q['samples'], 1)
                                 for q in seqs if q.get('samples'))))
    return dict(L_F=s * acc['F'], L_F4=s * sum(acc['elements'].values()) / 16, P=P, kept=kept,
                residual=1 - (kept + P), elements=elements, chi_raw=chi_raw, binned_raw=binned_raw,
                chi=chi_raw / kept, binned=binned_raw / kept,
                engine_binned=np.array([elements[k] / kept for k in ENGINE_KEYS]), zdirect=zdirect,
                dz_vs_table=stage.dz_vs_table,
                schedule_us=tl['t_four'] + stage.T_par + stage.T_term, scalar_front=s, u_sampling=u_samp,
                single_info=single_info, stage_info=dict(hinfo, total=len(hist)), max_keys=acc['max_keys'],
                wall_single_s=t_single, wall_stage_s=t_stage, op_build_s=stage.op_build_s, wall_s=time.time() - T0,
                K=stage.K, freqs=stage.freqs)
_G = {}


def _stage_hist(task):
    w, js = task
    return w, js, _G['stage'].history(w, js, group=True)


def run_stage(stage, hist, procs, verbose=True):
    """Weighted sums over the histories (retained group 'all')."""
    _G['stage'] = stage
    K = stage.K
    acc = dict(F=0.0, trace_K=0.0, trace_D=0.0, trace_U=0.0, elements={AL.ename(k): 0.0 for k in AL.GROUP},
               chi=np.zeros((ND, K), complex), binned=np.zeros(4), zdirect=0j, max_keys=0)
    t0 = time.time()

    def add(w, r):
        rg = r[0]
        acc['max_keys'] = max(acc['max_keys'], rg['keys'])
        acc['F'] += w * rg['F']
        for cls in ('K', 'D', 'U'):
            acc['trace_' + cls] += w * rg['trace_' + cls]
        for k, v in rg['elements'].items():
            acc['elements'][k] += w * v
        acc['chi'] += w * rg['chi']
        acc['binned'] += w * rg['binned']
        acc['zdirect'] += w * rg['zdirect']
    w0, js0 = hist[0]
    add(w0, stage.history(w0, js0, group=True))           # in the parent: the workers inherit its caches
    if verbose:
        log(f'      zero-event history done [{time.time() - t0:.0f}s]')
    rest = hist[1:]
    if procs > 1 and rest:
        with mp.get_context('fork').Pool(procs) as pool:
            for i, (w, js, r) in enumerate(pool.imap_unordered(_stage_hist, rest, chunksize=1)):
                add(w, r)
                if verbose and (i + 1) % max(1, len(rest) // 10) == 0:
                    log(f'      stage histories {i + 1}/{len(rest)} [{time.time() - t0:.0f}s]')
    else:
        for w, js in rest:
            add(w, stage.history(w, js, group=True))
    return acc


def density(chi, u, period=PERIOD, freqs=None):
    """Density of y (dimensionless, units of sqrt(pi)) from chi[:, k] = <exp(i f_k sqrt(pi) y)>, chi[:, 0] = 1."""
    K = chi.shape[1] - 1
    f = frequencies(K, period) if freqs is None else freqs
    amp = np.exp(-1j * np.outer(f[1:] * SQ, u))
    return (chi[:, :1].real + 2 * (chi[:, 1:] @ amp).real) / period
