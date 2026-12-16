"""Section VII numerical routines: encoder compilation."""

import hashlib
import json
import math
import numpy as np
from scipy.linalg import expm
OMEGA_R = 0.088 * np.pi          # beam-splitter angle per us (engine_A.OMEGA_R): coupling 0.044 MHz
SQ_RATE = 0.12                   # squeeze parameter per us (circuits.SQ_RATE)


def _beam_splitter(i, j, a):
    """Beam splitter (i, j) by angle a, built exactly as engine_A.encoder_segments' rot(i, j, a)."""
    G = np.zeros((8, 8))
    w = np.sign(a) * OMEGA_R
    for (u, v) in ((i, j), (i + 4, j + 4)):
        G[u, v] = -w
        G[v, u] = w
    return dict(kind='beam_splitter', modes=(int(i), int(j)), param=float(a), dur=float(abs(a) / OMEGA_R), G=G)


def _squeezer(m, r):
    """Squeezer on cavity m by r (q_m -> e^r q_m), built exactly as engine_A.encoder_segments' sq(m, r)."""
    G = np.zeros((8, 8))
    G[m, m] = np.sign(r) * SQ_RATE
    G[m + 4, m + 4] = -np.sign(r) * SQ_RATE
    return dict(kind='squeezer', modes=(int(m),), param=float(r), dur=float(abs(r) / SQ_RATE), G=G)


def segments():
    """The canonical routed SUM compilation (production branch), in application order; a fresh list on every call."""
    g = np.sqrt(3)
    r = np.arcsinh(g / 2)
    a = 0.5 * np.arctan2(2, g)
    route = np.arctan(1 / np.sqrt(2))
    return [_beam_splitter(1, 2, -np.pi / 4),
            _beam_splitter(1, 3, -route),
            _beam_splitter(0, 1, a),
            _squeezer(1, r),
            _squeezer(0, -r),
            _beam_splitter(0, 1, a - np.pi / 2),
            _beam_splitter(1, 3, route),
            _beam_splitter(1, 2, np.pi / 4)]


def fingerprint(segs=None):
    """Short hex string identifying the segment list (kind, cavities, angle or r and duration, 10 significant digits)."""
    segs = segments() if segs is None else segs
    rows = [[s['kind'], list(s['modes']), f"{s['param']:.9e}", f"{s['dur']:.9e}"] for s in segs]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:12]


def segment_rates(model, segs=None, bs_excess=True, sq_excess=True):
    """Loss rate (per us) of every cavity during every segment, as 4-vectors: cavity loss plus the pump-induced excess of
    the segment type on all four cavities (the Tier 1 shared-coupler reading, tier1_params.py)."""
    out = []
    for s in (segments() if segs is None else segs):
        if s['kind'] == 'squeezer':
            ex = model.kappa_sq if sq_excess else 0.0
        else:
            ex = model.kappa_bs if bs_excess else 0.0
        out.append(np.full(4, model.kappa + ex))
    return out


def _uniform_rates(segs, damping):
    rates = []
    for k, (s, v) in enumerate(zip(segs, damping)):
        v = np.asarray(v, float)
        if v.shape != (4,) or np.any(v != v[0]):
            raise ValueError(f"segment {k} ({s['kind']} {s['modes']}): loss rates {v.tolist()} are not the same on the four "
                             "cavities; the scalar rewrite Theta_c o N_Y o U needs mode-uniform loss (use general_channel)")
        rates.append(float(v[0]))
    return rates


def loss_channel(model, segs=None, nq=40, damping=None):
    """Encoder channel Theta_c o N_Y o U under mode-uniform, segment-dependent loss: dict(S, Y, c, T, segment_rates,
    segment_durations, fingerprint).  Numerically identical to tier1_sum.encoder_noise_t1(model) for the canonical list
    (same Gauss-Legendre formula and loop order).  damping: optional per-segment 4-vectors of loss rates (or a callable
    seg -> 4-vector), default segment_rates(model, segs); a segment whose rates differ between cavities raises."""
    segs = segments() if segs is None else segs
    if damping is None:
        damping = segment_rates(model, segs)
    elif callable(damping):
        damping = [damping(s) for s in segs]
    rates = _uniform_rates(segs, damping)
    T = sum(s['dur'] for s in segs)
    S = np.eye(8)
    for s in segs:
        S = expm(s['G'] * s['dur']) @ S
    Y = np.zeros((8, 8))
    gx, gw = np.polynomial.legendre.leggauss(nq)
    after = []
    Sacc = np.eye(8)
    for s in reversed(segs):
        after.append(Sacc.copy())
        Sacc = Sacc @ expm(s['G'] * s['dur'])
    after = after[::-1]
    Kcum, t0 = 0.0, 0.0
    for s, Sa, kap in zip(segs, after, rates):
        d, G = s['dur'], s['G']
        for x_, w_ in zip(gx, gw):
            tau = 0.5 * d * (x_ + 1)            # time inside the segment
            M = Sa @ expm(G * (d - tau))
            Y += 0.5 * d * w_ * (kap / 2) * math.exp(Kcum + kap * tau) * (M @ M.T)
        Kcum += kap * d
        t0 += d
    c = math.exp(-Kcum / 2)
    return dict(S=S, Y=Y, c=c, T=T, segment_rates=rates, segment_durations=[s['dur'] for s in segs],
                fingerprint=fingerprint(segs))
