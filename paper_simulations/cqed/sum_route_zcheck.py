"""SUM preparation and output characteristic functions."""

import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import c_rows
import tier1_sum as ts
from fockops import hermite_functions
N = 120
OLD_DIRS = np.eye(8)[[4, 6, 0, 4]] + np.eye(8)[[5, 7, 1, 6]]
S_DIR = np.array([1, 1, 1, 1, 0, 0, 0, 0], float)
PERIOD_OLD, K_OLD, STEP_OLD = 40.0, 220, 0.04          # columns 1, 2 and 4
PERIOD, K, STEP = 80.0, 440, 0.01                      # this column: s is broad for the SUM route


def states(dev, quiet):
    """Normalized output states of the four local preparations entering the encoder, the encoder channel, the kept
    weight before conditioning."""
    rec = json.loads((HERE / 'controls' / f'sum_{dev}.json').read_text())
    pars, order = rec['params'], tuple(rec['order'])
    model = c_rows._quiet() if quiet else c_rows.model_for(dev, 'headline')
    fac = [ts.coherent_factory(np.array(p)) for p in pars]
    tl = ts.route_timeline([ts._factory_timing(f, model, N, None) for f in fac], model, 'seeds_first', order)
    rhos = []
    for j, f in enumerate(fac):
        o = f(model, N, None, seed_wait=dict(native_us=tl['seed_native_us'][j], pumped_us=tl['seed_pumped_us'][j]))
        wait = tl['t_enc_start'] - tl['done'][j]
        rho = o['rho'] if quiet else ts.loss(o['rho'], np.exp(-model.kappa * wait
                                                              - model.kappa_sq_wait * tl['output_pumped_us'][j]))
        rhos.append(rho)
    enc = ts.encoder_noise_t1(model)
    weight = 1.0 if quiet else ((1 - model.initial_reset_discard()) * np.exp(-model.gup_idle * (tl['t_seed_total']
                                + enc['T'])) * np.prod([np.trace(x).real for x in rhos]))
    rhos = [x / x.trace().real for x in rhos]
    return dict(rhos=rhos, enc=enc, weight=float(weight))


def rotated_density(rho, angle, h):
    """Position density of the quadrature at angle `angle` (q cos + p sin) on the grid of h."""
    rot = np.exp(-1j * np.arange(rho.shape[0]) * angle)
    return np.sum(h * ((rot[:, None] * rho * rot.conj()[None, :]) @ h), axis=0).real


def chi_direction(st, d, freq, step):
    """Characteristic function of d.x_out at the frequencies freq."""
    enc = st['enc']
    x = np.arange(-24, 24 + step / 2, step)
    h = hermite_functions(x, N)
    back = enc['c'] * (d @ enc['S'])
    vals = np.exp(-.5 * freq ** 2 * enc['c'] ** 2 * (d @ enc['Y'] @ d)).astype(complex)
    for j, rho in enumerate(st['rhos']):
        a, b = back[j], back[j + 4]
        if np.hypot(a, b) < 1e-10:
            continue
        dens = rotated_density(rho, np.arctan2(b, a), h)
        vals *= np.exp(1j * np.outer(freq * np.hypot(a, b), x)) @ (dens * step)
    return vals, back
