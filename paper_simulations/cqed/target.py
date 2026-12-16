"""Independent position-grid checks of the four-mode target in Sec. VII."""
from itertools import product
from math import pi

import numpy as np
from scipy.linalg import eigvalsh
from scipy.signal import fftconvolve

r = np.sqrt(pi)


def same(x, y, tol=1e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def schmidt(subdivisions):
    t = 0.1
    h = r/subdivisions
    q = h*np.arange(-10*subdivisions,10*subdivisions+1)
    n = np.arange(-16,17)[:,None]
    peaks = np.exp(-pi*t*n*n/2-(q-n*r*np.sqrt(1-t*t))**2/(2*t))
    g = np.array([peaks.sum(0), ((-1.)**n*peaks).sum(0)])
    # Inverse SUM shifts the first mode by the sum of the three traced positions.
    count = len(q)
    v = h*np.arange(-20*subdivisions,20*subdivisions+1)
    sums = np.arange(-(count-1),count)
    g_shift = [np.interp(v[:,None]+h*sums,q,u,left=0,right=0) for u in g]
    reduced = np.zeros((len(v),len(v)))
    for a,b in product(range(2),repeat=2):
        u = g[a]*g[b]
        h3 = fftconvolve(fftconvolve(u,u),u)
        offset = len(h3)//2
        reduced += (g_shift[a]*h3[offset+sums]) @ g_shift[b].T
    same(np.trace(reduced),((g @ g.T)**4).sum(),1e-10*np.trace(reduced))
    reduced /= np.trace(reduced)
    return eigvalsh(reduced,subset_by_index=[len(v)-1,len(v)-1])[0]


def decoded_target(samples):
    # Middle of each position bin has positive or negative sign, alternating.
    cell = np.arange(-12,13)
    q = r*(cell[:,None]+(np.arange(samples)+0.5)/samples-0.5)
    parity = np.sign(np.cos(r*q)).reshape(-1)
    n = np.arange(-16,17)[:,None]
    t = .1
    peaks = np.exp(-pi*t*n*n/2-(q.reshape(-1)-n*r*np.sqrt(1-t*t))**2/(2*t))
    g = np.array([peaks.sum(0),((-1.)**n*peaks).sum(0)])
    # Fourier series of sign(cos(sqrt(pi) p)) shifts q by odd grid periods.
    local = {}
    for z in [0,1]:
        wave = g*parity**z
        local[0,z] = g @ wave.T
        translated = np.zeros_like(wave)
        for k in range(1,len(cell),2):
            c = 2*np.sin(k*pi/2)/(k*pi)
            translated[:,:-k*samples] += c*wave[:,k*samples:]
            translated[:,k*samples:] += c*wave[:,:-k*samples]
        local[1,z] = g @ translated.T
    total=0.
    for x in product((0,1),repeat=4):
        if sum(x)%2: continue
        for z in [0,1]:
            total += np.prod([local[j,z] for j in x],axis=0).sum()
    return total/(16*(local[0,0]**4).sum())


if __name__ == '__main__':
    bounds = np.array([schmidt(j) for j in (14, 18)])
    same(bounds[0], bounds[1], 1e-9)
    same(bounds, 0.444520, 5e-7)
    print('SUM fidelity bound across 1|234', bounds)
    f4 = np.array([decoded_target(j) for j in (256, 512)])
    same(f4[0], f4[1], 1e-6)
    same(f4, 0.9994, 5e-5)
    print('Decoded fidelity of the damped target', f4)
