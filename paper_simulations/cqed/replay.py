"""Recompute the four-cavity data from the selected pulse controls in Sec. VII."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import fft, fftshift

import am_lib as al
import am_pipeline as pipeline
import grid_peaks_reduced as red
import grid_peaks_noiseless as ideal
import sum_route_zcheck as sr
import tier1_sum as ts
from encoder_factories12 import Factory

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'reference'
DEVICES = ('Nord', 'Yale')
L = np.sqrt(np.pi)


def controls(device):
    return json.loads((HERE / 'controls' / f'sum_{device}.json').read_text())


def check_save(out, name, arrays, tol=1e-8):
    """Check all plotted arrays in a file, rejecting NaNs and missing data."""
    with np.load(REFERENCE / name, allow_pickle=False) as ref:
        if set(ref.files) != set(arrays):
            raise ValueError(f'Unexpected keys in {name}')
        worst = 0.
        for key, x in arrays.items():
            value = np.asarray(x)
            if value.shape != ref[key].shape or not np.isfinite(value).all():
                raise ValueError(f'Bad data for {name} {key}')
            np.testing.assert_allclose(value, ref[key], rtol=0, atol=tol, equal_nan=False, err_msg=key)
            worst = max(worst, float(np.max(np.abs(value - ref[key]))))
    np.savez_compressed(out / name, **arrays)
    print(f'{name} PASS, maximum absolute difference {worst:.3g}', flush=True)


def reduced_ideal(out):
    with tempfile.TemporaryDirectory() as tmp:
        ideal.simulate(Path(tmp))
        name = 'density_reduced_noiseless_engine.npz'
        with np.load(Path(tmp) / name) as a:
            # Replace the earlier signed sum by the actual Z check in the third column.
            check_save(out, name, dict(chi=a['chi'][[0, 1, 4, 3]], freq=a['freq'], period=a['period']))
        info = json.loads((Path(tmp) / name.replace('.npz', '.json')).read_text())
        np.testing.assert_allclose(info['F_engine'], info['F_stored'], rtol=0, atol=1e-8)
        write(out, 'reduced_ideal', info)


def sum_marginals(device):
    """Noiseless SUM columns 1, 2 and 4. Trace the qubit and convolve retained momentum bins."""
    cfg = controls(device)
    pts = 24
    n = 2 * pts**2
    ix = np.arange(n) - n // 2
    pm = []
    for p in cfg['params']:
        state, _ = Factory(ix * L / pts, cfg['depth']).propagate(p)
        pm.append(np.sum(abs(fftshift(fft(state, norm='ortho'), axes=-1))**2, axis=0))
    add = (ix[:, None] + ix[None, :] + n // 2) % n
    # The encoder keeps p1 and subtracts p1 from each of p2, p3 and p4.
    pairs = [pm[0][None, :] * pm[j][add] for j in (1, 2)]
    leaves = pm[3][add] @ (pm[0][:, None] * pm[2][add])
    keep = abs(ix) <= 9 * pts
    axis = ix[keep] / pts
    dx = axis[1] - axis[0]
    m = len(axis)
    bins = np.indices((m, m)).sum(axis=0).ravel()
    curves = []
    for joint in (pairs[0], leaves, pairs[1]):
        np.testing.assert_allclose(joint.sum(), 1, atol=2e-10, rtol=0)
        weights = joint[keep, :][:, keep] * pts**2
        curves.append(np.bincount(bins, weights.ravel(), minlength=2*m-1) * dx)
    return np.arange(1-m, m) * dx, np.array(curves)


def sum_curves(out):
    freq = np.arange(sr.K_OLD + 1) * 2 * np.pi / (sr.PERIOD_OLD * L)
    freq_z = np.arange(sr.K + 1) * 2 * np.pi / (sr.PERIOD * L)
    curves = {}
    check = dict(freq=freq_z, period=sr.PERIOD)
    for dev in DEVICES:
        print(f'{dev}: solving the local Lindblad equations and applying the SUM channel', flush=True)
        axis, density = sum_marginals(dev)
        curves[f'{dev}_noiseless_u'] = axis
        curves[f'{dev}_noiseless_density'] = density
        for tag in ('noisy', 'noiseless'):
            state = sr.states(dev, tag == 'noiseless')
            check[f'{dev}_{tag}_chi'] = sr.chi_direction(state, sr.S_DIR, freq_z, sr.STEP)[0]
            if tag == 'noisy':
                curves[f'{dev}_noisy_freq'] = freq
                curves[f'{dev}_noisy_period'] = sr.PERIOD_OLD
                curves[f'{dev}_noisy_chi'] = np.array([
                    sr.chi_direction(state, v, freq, sr.STEP_OLD)[0]
                    for v in sr.OLD_DIRS[[0, 1, 3]]])
    check_save(out, 'sum_route_curves.npz', curves)
    check_save(out, 'sum_route_s.npz', check)


def write(out, name, data):
    text = json.dumps(data, allow_nan=False, indent=2, default=lambda v: np.asarray(v).tolist())
    (out / (name + '.json')).write_text(text + '\n')


def compare_table(dev, route, summary):
    """Report differences in units of the archived numerical uncertainty."""
    ref = json.loads((REFERENCE / 'cqed.json').read_text())[dev][route]
    clock = 'schedule_us' if route == 'reduced' else 'time_us'
    np.testing.assert_allclose(summary[clock], ref['time_us'], rtol=0, atol=1e-8)
    for metric in ('F', 'F4'):
        key = metric + '_interval' if route == 'reduced' else metric
        delta = np.asarray(summary[key]) - ref[metric]
        if delta.shape != (2,) or not np.isfinite(delta).all():
            raise ValueError(f'Invalid interval for {dev} {route} {metric}')
        print(f'{dev} {route} {metric}: endpoint differences {delta}, '
              f'maximum {np.max(abs(delta)) / ref["u"][metric]:.3g} times archived u')


def reduced(dev, out, workers, mode):
    d, _ = al.load_design(red.DESIGN)
    model = al.model_for(dev)
    opts = dict(Nh=140, Nk=120, Np=180, pts=16, half=16, samples=100, nqf=4, nqp=2,
                seed=1, procs=workers, order0=(mode == 'order0'), group=True, K=200)
    if mode == 'table':
        row = pipeline.run_pipeline(d, model, opts)
    else:
        row = red.run_density(d, model, opts)
    fields = ('L_F', 'L_F4', 'P', 'residual', 'schedule_us', 'u_sampling')
    if mode == 'table':
        fields += ('F_interval', 'F4_interval')
    elif mode == 'order0':
        ref = json.loads((REFERENCE / 'cqed.json').read_text())[dev]['order0']
        for k, expected in ref.items():
            np.testing.assert_allclose(row[k], expected, rtol=0, atol=1e-8, err_msg=k)
    summary = {k: row[k] for k in fields}
    write(out, f'reduced_{mode}_{dev}', summary)
    print(dev, mode, summary, flush=True)
    if mode == 'table':
        compare_table(dev, 'reduced', summary)
    if mode == 'curves':
        chi = np.ones((red.ND, 201), complex)
        chi[:, 1:] = row['chi']
        check_save(out, f'density_reduced_{dev}.npz',
                   dict(chi=chi[[0, 1, 4, 3]], freq=red.frequencies(200), period=red.PERIOD))


def sum_table(dev, out, smoke=False, quiet=False):
    cfg = controls(dev)
    factories = [ts.coherent_factory(np.asarray(p)) for p in cfg['params']]
    f_log, f_blocks, g_log, g_blocks = (0, 1, 0, 1) if smoke or quiet else (7, 6, 8, 4)
    model = sr.c_rows._quiet() if quiet else al.model_for(dev)
    row = ts.run_route(factories, model, sr.N, log2=f_log, blocks=f_blocks,
                       group_log2=g_log, group_blocks=g_blocks, schedule='seeds_first',
                       order=tuple(cfg['order']), sobol_seed=4242, y_factor='eigh')
    summary = {k: row[k] for k in ('F', 'F4', 'P', 'time_us', 'sampling', 'F_cond_se', 'truncation_deficit')}
    summary['F4_cond_se'] = row['group_cond']['F4_se']
    label = 'ideal' if quiet else 'smoke' if smoke else 'table'
    if quiet:
        target = {'Nord': (0.32726905, 0.85365314), 'Yale': (0.38877004, 0.90607869)}
        np.testing.assert_allclose([row['F'][0], row['F4'][0]], target[dev], rtol=0, atol=1e-7)
    write(out, f'sum_{label}_{dev}', summary)
    print(dev, label, summary, flush=True)
    if label == 'table':
        compare_table(dev, 'sum', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['ideal', 'sum-curves', 'reduced-curves', 'order0',
                                           'sum-table', 'sum-smoke', 'sum-ideal', 'reduced-table'])
    parser.add_argument('--device', choices=DEVICES)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path, default=Path('runs/cqed'))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.action in ('ideal', 'sum-curves') and args.device:
        parser.error('This calculation is shared by both devices')
    if not __debug__ or args.out.resolve() == REFERENCE:
        parser.error('Enable assertions and choose an output directory separate from the references')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == 'ideal':
        reduced_ideal(args.out)
    elif args.action == 'sum-curves':
        sum_curves(args.out)
    else:
        for dev in ([args.device] if args.device else DEVICES):
            if args.action.startswith('sum-'):
                sum_table(dev, args.out, args.action == 'sum-smoke', args.action == 'sum-ideal')
            else:
                reduced(dev, args.out, args.workers, args.action.removeprefix('reduced-'))


if __name__ == '__main__':
    main()
