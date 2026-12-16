"""Section VII numerical routines: tier1 halfstab."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import expm, logm
import noise_tools as nt
from engine_star import Loss, fastdisp
OPS = {'lower': np.array([[0., 1.], [0., 0.]], complex), 'raise': np.array([[0., 0.], [1., 0.]], complex),
       'ground': np.diag([1., 0.]).astype(complex), 'excited': np.diag([0., 1.]).astype(complex),
       'z': np.diag([1., -1.]).astype(complex)}


def force_ops(m):
    return [(k, r) for k, r in (('lower', m.gdn), ('raise', m.gup), ('z', m.gz)) if r != 0]


def pulse_ops(m):
    ops = [('ground', m.gdn), ('lower', m.gdn), ('excited', m.gup), ('raise', m.gup), ('z', z_coefficient(m))]
    return [(k, c) for k, c in ops if c != 0]


def pulse_scalar_rate(m):
    return 0.75 * (m.gdn + m.gup) + m.gz


def z_coefficient(m):
    """c_z = gamma_z - (Gamma_dn + Gamma_up)/4, the weight of the Z rho Z events during pulses: the only event weight of
    the series that can be negative (force events carry the rates Gamma_dn, Gamma_up, gamma_z).  c_z >= 0 iff
    T2E <= T1/(1 + n_th)."""
    return m.gz - (m.gdn + m.gup) / 4


def with_generators(ev):
    out = []
    for e in ev:
        e = dict(e)
        if e['kind'] == 'rot' and e['dur'] > 0:
            e['G'] = logm(e['U'])
        out.append(e)
    return out


def variant(ev, jumps, m):
    """Event list of one history (lossrelax.variant with the generalized no-event damping during forces)."""
    gs = m.gdn + m.gup + m.gz
    if gs == 0 and not jumps:
        return ev, False
    out, split0 = [], False
    for i, e in enumerate(ev):
        here = sorted((f, k) for n, f, k in jumps if n == i)
        if e['dur'] <= 0:
            assert not here
            out.append(e)
            continue
        cuts = [0.] + [f for f, _ in here] + [1.]
        for n, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            d = e['dur'] * (b - a)
            if e['kind'] == 'rot':
                out.append(dict(kind='rot', U=expm((b - a) * e['G']) if here else e['U'], dur=d))
            else:
                out.append(dict(kind='force', mode=e['mode'], disp=np.asarray(e['disp'], float) * (b - a), dur=d))
                out.append(dict(kind='rot', U=np.diag([np.exp(-0.5 * (m.gup + m.gz) * d),
                                                       np.exp(-0.5 * (m.gdn + m.gz) * d)]).astype(complex), dur=0.))
            if n < len(here):
                out.append(dict(kind='rot', U=OPS[here[n][1]], dur=0.))
                split0 = split0 or (e['kind'] == 'force' and e['mode'] == 0)
    return out, split0


def histories(ev, m, nq_force, nq_pulse, samples, rng, order0_only=False, skip_tol=1e-6):
    """skip_tol: gates with (total rate) x duration below it get no order-1 term (lossrelax's 1e-6)."""
    durs = np.array([e['dur'] for e in ev])
    force = np.array([e['kind'] == 'force' for e in ev])
    fops, pops = force_ops(m), pulse_ops(m)
    rf = float(sum(r for _, r in fops))
    rp = float(sum(abs(c) for _, c in pops))
    Tf, Tp = float(durs[force].sum()), float(durs[~force].sum())
    scal = float(np.exp(-pulse_scalar_rate(m) * Tp))
    rate = np.where(force, rf, rp) * durs
    lam = float(rate.sum())
    w2 = scal * float(np.expm1(lam) - lam)
    info = dict(active_us=Tf + Tp, pulses_us=Tp, lam=lam, order1=0, samples=0, weight_orders_ge2=w2,
                skipped_order1_weight=float(sum(scal * rate[i] for i, e in enumerate(ev)
                                                if e['dur'] > 0 and (m.gdn + m.gup + m.gz) * e['dur'] < skip_tol)),
                skipped_gates=int(sum(1 for e in ev if e['dur'] > 0 and (m.gdn + m.gup + m.gz) * e['dur'] < skip_tol)))
    hist = [(scal, [])]
    gs = m.gdn + m.gup + m.gz
    if gs == 0 or order0_only:
        return hist, info
    for i, e in enumerate(ev):
        if gs * e['dur'] < skip_tol or e['dur'] <= 0:
            continue
        x, w = leggauss(nq_force if force[i] else nq_pulse)
        for xx, ww in zip(x, w):
            for k, c in (fops if force[i] else pops):
                hist.append((scal * e['dur'] * ww / 2 * c, [(i, (xx + 1) / 2, k)]))
                info['order1'] += 1
    pf = np.array([r for _, r in fops]) / rf if rf > 0 else None
    pk = np.array([abs(c) for _, c in pops]) / rp if rp > 0 else None
    for _ in range(samples):
        n = 0
        while n < 2:
            n = rng.poisson(lam)
        js, sign = [], 1.
        for i in rng.choice(len(ev), size=n, p=rate / lam):
            if force[i]:
                k = fops[0][0] if len(fops) == 1 else fops[rng.choice(len(fops), p=pf)][0]
            else:
                q = rng.choice(len(pops), p=pk)
                k = pops[q][0]
                sign *= np.sign(pops[q][1])
            js.append((int(i), float(rng.uniform()), k))
        hist.append((sign * w2 / samples, sorted(js)))
        info['samples'] += 1
    return hist, info
