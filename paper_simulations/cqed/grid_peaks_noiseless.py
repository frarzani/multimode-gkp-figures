"""Independent momentum-grid propagation for the reduced circuit."""

import json
import time
from pathlib import Path
import numpy as np
from scipy.fft import fft, ifft
HERE = Path(__file__).resolve().parent
import amom_engine as A
from grid_peaks_reduced import D_SPEC, LABELS, PERIOD, S_INDEX, frequencies, density
KEY = 'best with resets within Sec. VII N=3 schedule (<= 74.6 us Yale)'


def simulate(OUT, K=200):
    t0 = time.time()
    rec = json.loads((HERE / 'controls/reduced.json').read_text())
    d = A.Design.from_description(rec['design'])
    g = A.Grid(16, 32)                                  # box +-32 sqrt(pi): no wrap-around for the q translations
    ev = A.ChainEvaluator(g)
    F = ev.fidelity(d)
    maps = ev._sm(d)
    four = ev.four_maps(d)
    x, h, om = g.x, g.h, g.omega

    def ident(bra, ket):
        return np.sum(np.conj(bra) * ket) * h

    def pmul(f):
        ph = np.exp(1j * f * x)
        return lambda bra, ket: np.sum(np.conj(bra) * ph * ket) * h

    def qshift(f):
        mul = np.exp(-1j * om * f)
        return lambda bra, ket: np.sum(np.conj(bra) * ifft(fft(ket) * mul)) * h
    norm = ev.expect(d, four, [ident] * 4, maps)
    freqs = frequencies(K)
    chi = np.ones((len(D_SPEC), K + 1), complex)
    for k in range(1, K + 1):
        f = freqs[k]
        for di, spec in enumerate(D_SPEC):
            ops = []
            for s in spec:
                if s is None:
                    ops.append(ident)
                elif s[0] == 'p':
                    ops.append(pmul(s[1] * f))
                else:
                    ops.append(qshift(s[1] * f))
            chi[di, k] = ev.expect(d, four, ops, maps) / norm
    # binned generators from the engine's own operators, extrapolated in the grid step
    names = {'X1X2': '(0, 1, 1, 0, 0)', 'X3X4': '(0, 0, 0, 1, 1)', 'Z1Z2Z3Z4': '(1, 0, 0, 0, 0)',
             'X1X3': '(0, 1, 0, 1, 0)'}
    binned = {}
    for pts in (16, 32, 64):
        f4, el = A.ChainEvaluator(A.Grid(pts, 16)).F4_chain(d)
        if pts == 16:
            f4_base = f4
            np.testing.assert_allclose(f4, rec['F4'], atol=1e-8, rtol=0)
        binned[pts] = {n: el[k] for n, k in names.items()}
    extrap = {n: binned[64][n] + (binned[64][n] - binned[32][n]) / 3 for n in names}
    u = np.arange(-2000, 2000) * 0.01
    dens = density(chi, u)
    np.savez(OUT / 'density_reduced_noiseless_engine.npz', chi=chi, freq=freqs, period=PERIOD, u=u, density=dens)
    out = dict(design_key=KEY, F_engine=F, F4_engine=f4_base, F_stored=rec['F'], norm=complex(norm).real, period=PERIOD, K=K,
               directions=LABELS, binned_grid=binned, binned_extrapolated=extrap,
               density_mass=(dens.sum(axis=1) * 0.01).tolist(), density_min=dens.min(axis=1).tolist(),
               largest_last_five=np.max(np.abs(chi[:, -5:]), axis=1).tolist(),
               s_stabilizer=[chi[S_INDEX, int(round(PERIOD / 2))].real, chi[S_INDEX, int(round(PERIOD / 2))].imag],
               wall_s=time.time() - t0)
    json.dump(out, open(OUT / 'density_reduced_noiseless_engine.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'binned_grid'}, indent=1))
