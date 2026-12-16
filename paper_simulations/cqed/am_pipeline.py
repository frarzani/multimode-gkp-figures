"""Assemble retained branches, discards and stabilizer estimates."""

import math
import multiprocessing as mp
import time
import numpy as np
import am_lib as AL
from am_lib import TH, TS, A, E, loss, gaussian_state, loss_cov, log
GROUPS = ('R0', 'R1', 'all')


def timeline(d, model, ev_single, reset_free):
    """Seed covariances at the start of each sequence and the times of the schedule."""
    t = model.reset_us if model.initial_reset else 0.0
    t_init = t
    dbs = [d.db13] * 3 + [d.db4]
    seed_end, Vseed = {}, {}
    for m in range(4):
        V, dur = AL.seed_cov(dbs[m], model)
        t += dur
        seed_end[m], Vseed[m] = t, V
    t_seeds_end = t
    start, done = {}, {}
    for j in range(3):
        start[j] = t
        t += AL.events_time(ev_single[j])
        if not reset_free:
            t += model.reset_us
        done[j] = t
    t_four = t
    covs = {}
    for m in range(4):
        V = loss_cov(Vseed[m], math.exp(-(model.kappa + model.kappa_sq_wait) * (t_seeds_end - seed_end[m])))
        t_start = start[m] if m < 3 else t_four
        covs[m] = loss_cov(V, math.exp(-model.kappa * (t_start - t_seeds_end)))
    return dict(t_init=t_init, seed_end=seed_end, t_seeds_end=t_seeds_end, t_seed_total=t_seeds_end - t_init,
                start=start, done=done, t_four=t_four, covs=covs)


def class_sums(diag, model):
    """(..., 2, N, N) diagonal transmon blocks -> kept / discarded / plain-trace cavity operators at a reset."""
    wg, we = model.kept_weights()
    return dict(K=wg * diag[..., 0, :, :] + we * diag[..., 1, :, :],
                D=model.pg * diag[..., 0, :, :] + model.pe * diag[..., 1, :, :],
                U=diag[..., 0, :, :] + diag[..., 1, :, :])


def run_pipeline(d, model, opts, quiet_pre=True, verbose=True):
    """opts: dict(Nh, Nk, pts, half, samples, nqf, nqp, seed, procs, order0, extra, group).
    Returns the result dict (L, P, intervals, brackets, parts)."""
    T0 = time.time()
    reset_free = not all(d.resets[:3])
    Nh, Nk = opts['Nh'], opts['Nk']
    rng = np.random.default_rng(opts.get('seed', 1))
    grid_a = A.Grid()
    amev = A.ChainEvaluator(grid_a)
    # ------------------------------------------------------------------ events and design-step rotations
    gates = [AL.single_gates(d, j) for j in range(3)]
    ev_single = [AL.single_events(gates[j], d.db13) for j in range(3)]
    pre_single = None
    if not reset_free:
        pre_single = [TS.prereset_rotation(AL.single_transmon_state(d.single[j], d.vs[j], d.db13, grid_a))
                      for j in range(3)]
        ev_single = [AL.with_prerot(ev_single[j], pre_single[j]) for j in range(3)]
    rhoT4 = AL.four_transmon_state(d, amev)
    pre4 = TS.prereset_rotation(rhoT4)
    ev4 = AL.with_prerot(AL.four_events(AL.four_gates(d)), pre4)
    tl = timeline(d, model, ev_single, reset_free)
    # ------------------------------------------------------------------ single-mode sequences
    procs = opts.get('procs', 4)
    nqf, nqp, S = opts.get('nqf', 4), opts.get('nqp', 2), opts.get('samples', 100)
    order0 = opts.get('order0', False)
    rho_seed = [gaussian_state(tl['covs'][j], Nh).astype(complex) for j in range(3)]
    single_info = []
    if not reset_free:
        # orders 0 and 1 for the three cavities at once (identical event lists), sampled orders per cavity
        rho0 = np.zeros((3, 2, 2, Nh, Nh), complex)
        for j in range(3):
            rho0[j, 0, 0] = rho_seed[j]
        r01 = AL.single_stage(ev_single[0], rho0, model, Nh, nqf, nqp, 0, rng, procs, order0, opts.get('extra', 160),
                              False, verbose)
        orders = {o: r01['orders'][o].copy() for o in (0, 1, 2)}
        for j in range(3):
            assert AL.events_time(ev_single[j]) == AL.events_time(ev_single[0])
        w2s = []
        if not order0 and S > 0:
            for j in range(3):
                rj = AL.single_stage(ev_single[j], rho0[j:j + 1], model, Nh, nqf, nqp, S, rng, procs, False,
                                     opts.get('extra', 160), False, verbose, sampled_only=True)
                orders[2][j] = rj['orders'][2][0]
                w2s.append(rj['info'])
        for j in range(3):
            info = dict(r01['info'])
            if w2s:
                info.update(samples=w2s[j]['samples'], weight_orders_ge2=w2s[j]['weight_orders_ge2'])
            else:
                info.update(samples=0)
            single_info.append(info)
        # block-boundary reset: class weights, cavity loss over the reset, then native loss until the four-mode start
        eta_reset = math.exp(-model.kappa * model.reset_us)
        cum = {}
        for g, osel in (('R0', (0,)), ('R1', (0, 1)), ('all', (0, 1, 2))):
            diag = sum(orders[o] for o in osel)                                       # (3, 2, N, N)
            cs = class_sums(diag, model)
            cum[g] = {cls: loss(v, eta_reset) for cls, v in cs.items()}
        label_inputs = {}
        for j in range(3):
            eta_w = math.exp(-model.kappa * (tl['t_four'] - tl['done'][j]))
            label_inputs[j] = [loss(cum[g]['K'][j], eta_w) for g in GROUPS]
        taus = [np.array([[1, 0], [0, 0]], complex)]
        combos = [((gi, gi, gi), 0, 1.0, gi) for gi in range(3)]
        single_traces = {g: {cls: [float(np.trace(cum[g][cls][j]).real) for j in range(3)] for cls in ('K', 'D', 'U')}
                         for g in GROUPS}
    else:
        # chain: cavity 0 from |g><g|, cavities 1 and 2 from each transmon basis operator |s><s'|
        rho0 = np.zeros((9, 2, 2, Nh, Nh), complex)
        rho0[0, 0, 0] = rho_seed[0]
        basis = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for j in (1, 2):
            for b, (s, sp) in enumerate(basis):
                rho0[1 + 4 * (j - 1) + b, s, sp] = rho_seed[j]
        r01 = AL.single_stage(ev_single[0], rho0, model, Nh, nqf, nqp, 0, rng, procs, order0, opts.get('extra', 160),
                              True, verbose)
        orders = {o: r01['orders'][o].copy() for o in (0, 1, 2)}
        w2s = []
        if not order0 and S > 0:
            for j, sl in ((0, slice(0, 1)), (1, slice(1, 5)), (2, slice(5, 9))):
                rj = AL.single_stage(ev_single[j], rho0[sl], model, Nh, nqf, nqp, S, rng, procs, False,
                                     opts.get('extra', 160), True, verbose, sampled_only=True)
                orders[2][sl] = rj['orders'][2]
                w2s.append(rj['info'])
        for j in range(3):
            info = dict(r01['info'])
            if w2s:
                info.update(samples=w2s[j]['samples'], weight_orders_ge2=w2s[j]['weight_orders_ge2'])
            else:
                info.update(samples=0)
            single_info.append(info)
        # components: X0[(t1,t1')], X1[(b1 -> t2,t2')], X2[(b2 -> t3,t3')], waits under native loss
        label_inputs = {0: [], 1: [], 2: []}
        for g, osel in (('R0', (0,)), ('R1', (0, 1)), ('all', (0, 1, 2))):
            full = sum(orders[o] for o in osel)                                       # (9, 2, 2, N, N)
            eta0 = math.exp(-model.kappa * (tl['t_four'] - tl['done'][0]))
            eta1 = math.exp(-model.kappa * (tl['t_four'] - tl['done'][1]))
            for (t, tp) in basis:
                label_inputs[0].append(loss(full[0, t, tp], eta0))
            for b in range(4):
                for (t, tp) in basis:
                    label_inputs[1].append(loss(full[1 + b, t, tp], eta1))
            for b in range(4):
                for (t, tp) in basis:
                    label_inputs[2].append(full[5 + b, t, tp])
        taus = []
        for (s, sp) in basis:
            tau = np.zeros((2, 2), complex)
            tau[s, sp] = 1.0
            taus.append(tau)
        combos = []
        for gi in range(3):
            for b1 in range(4):
                for b2 in range(4):
                    for b3 in range(4):
                        combos.append(((gi * 4 + b1, gi * 16 + b1 * 4 + b2, gi * 16 + b2 * 4 + b3), b3, 1.0, gi))
        single_traces = None
    t_single = time.time() - T0
    if verbose:
        log(f'   single-mode sequences done [{t_single:.0f}s]')
    # ------------------------------------------------------------------ four-mode stage
    x = E.grid(opts.get('pts', 16), opts.get('half', 16))
    tg = E.Target(x)
    rho_k = gaussian_state(tl['covs'][3], Nk).astype(complex)
    stage = AL.CheckStage(ev4, 3, model, x, tg, Nk, rho_k, label_inputs, taus, combos, extra=opts.get('extra', 160),
                          exact_ops=opts.get('exact_ops', True), Np=opts.get('Np', 180))
    hist, hinfo = TH.histories(stage.events, model, nqf, nqp, S, rng, order0_only=order0)
    res = run_stage(stage, hist, procs, opts.get('group', True), verbose)
    t_stage = time.time() - T0 - t_single
    # ------------------------------------------------------------------ assemble
    P_init = model.initial_reset_discard()
    idle = math.exp(-model.gup_idle * tl['t_seed_total'])
    s = (1 - P_init) * idle
    out = dict(reset_free=reset_free, schedule_us=tl['t_four'] + stage.T_par + stage.T_term, t_four=tl['t_four'],
               T_four=stage.T_par, T_term=stage.T_term, t_seeds=tl['t_seed_total'], scalar_front=s,
               prereset_single=[float(p[1]) for p in pre_single] if pre_single else None, prereset_four=float(pre4[1]),
               transmon_before_four_reset_noiseless=[[float(v.real), float(v.imag)] for v in rhoT4.ravel()],
               single_info=single_info, stage_info=dict(hinfo, total=len(hist)), label_ranks=stage.label_ranks,
               wall_single_s=t_single, wall_stage_s=t_stage, groups={})
    for g in GROUPS:
        acc = res[g]
        L_F = s * acc['F']
        kept = s * acc['trace_K']
        term = s * acc['trace_D']
        if not reset_free:
            st = single_traces[g]
            ks, ds, us = st['K'], st['D'], st['U']
            prod_k = ks[0] * ks[1] * ks[2]
            u_stage = acc['trace_U'] / prod_k if prod_k > 0 else 0.0
            disc = [s * ds[0] * us[1] * us[2] * u_stage, s * ks[0] * ds[1] * us[2] * u_stage,
                    s * ks[0] * ks[1] * ds[2] * u_stage]
        else:
            disc = []
        P = P_init + (1 - P_init) * (1 - idle) + sum(disc) + term
        resid = 1 - (kept + P)
        rec = dict(L_F=L_F, P=P, kept=kept, residual=resid, P_parts=dict(initial_reset=P_init,
                   idle_window=(1 - P_init) * (1 - idle), sequence_resets=disc, terminal_reset=term),
                   stage=acc)
        if 'elements' in acc:
            rec['L_F4'] = s * sum(acc['elements'].values()) / 16
            rec['elements'] = {k: s * v for k, v in acc['elements'].items()}
        out['groups'][g] = rec
    a = out['groups']['all']
    out['L_F'], out['P'], out['residual'] = a['L_F'], a['P'], a['residual']
    out['F_interval'] = [a['L_F'] - max(0.0, -a['residual']), a['L_F'] + a['P'] + max(0.0, a['residual'])]
    if 'L_F4' in a:
        out['L_F4'] = a['L_F4']
        out['F4_interval'] = [a['L_F4'] - max(0.0, -a['residual']), a['L_F4'] + a['P'] + max(0.0, a['residual'])]
    # brackets from the retained sets (positivity): L_R <= L <= L_R + w_R
    br = {}
    for g in ('R0', 'R1'):
        r = out['groups'][g]
        w = 1 - r['P'] - r['kept']
        br[g] = dict(F=[r['L_F'], r['L_F'] + w], F4=[r.get('L_F4'), (r.get('L_F4') or 0) + w], w=w)
    out['brackets'] = br
    # sampling bound (one sigma, half-range w2/2, every history positive), skipped first-order weight
    cz = TH.z_coefficient(model)
    half = 0.5 if cz >= 0 else 1.0
    seqs = single_info + [out['stage_info']]
    out['u_sampling'] = float(math.sqrt(sum((q['weight_orders_ge2'] * half) ** 2 / max(q['samples'], 1)
                                            for q in seqs if q.get('samples'))))
    out['u_skipped'] = float(sum(q.get('skipped_order1_weight', 0.0) for q in seqs))
    out['c_z'] = cz
    out['wall_s'] = time.time() - T0
    return out
_G = {}


def _stage_hist(task):
    w, js = task
    return w, js, _G['stage'].history(w, js, group=_G['group'])


def run_stage(stage, hist, procs, group=True, verbose=True):
    """Sum the histories of the CheckStage; returns per retained group the weighted sums."""
    _G['stage'], _G['group'] = stage, group
    ngrp = 3
    acc = {g: dict(F=0.0, trace_K=0.0, trace_D=0.0, trace_U=0.0) for g in GROUPS}
    if group:
        for g in GROUPS:
            acc[g]['elements'] = {AL.ename(k): 0.0 for k in AL.GROUP}
    order0_rec = None
    t0 = time.time()
    maxkeys = 0

    def add(w, js, r):
        nonlocal order0_rec, maxkeys
        o = len(js)
        maxkeys = max(maxkeys, max(rr['keys'] for rr in r))
        for gi, g in enumerate(GROUPS):
            if (g == 'R0' and o > 0) or (g == 'R1' and o > 1):
                continue
            rg = r[gi]
            acc[g]['F'] += w * rg['F']
            for cls in ('K', 'D', 'U'):
                acc[g]['trace_' + cls] += w * rg['trace_' + cls]
            if group:
                for k, v in rg['elements'].items():
                    acc[g]['elements'][k] += w * v
        if o == 0:
            order0_rec = dict(weight=w, values=r)
    if procs > 1 and len(hist) > 1:
        # the zero-jump history first, in the parent: the workers inherit its displacement and label-factor caches
        w0, js0 = hist[0]
        add(w0, js0, stage.history(w0, js0, group=group))
        with mp.get_context('fork').Pool(procs) as pool:
            for i, (w, js, r) in enumerate(pool.imap_unordered(_stage_hist, hist[1:], chunksize=1)):
                add(w, js, r)
                if verbose and (i + 1) % max(1, len(hist) // 10) == 0:
                    log(f'      stage histories {i + 1}/{len(hist)} [{time.time() - t0:.0f}s]')
    else:
        for i, (w, js) in enumerate(hist):
            add(w, js, stage.history(w, js, group=group))
    for g in GROUPS:
        acc[g]['max_keys'] = maxkeys
    acc['order0'] = order0_rec
    return acc
