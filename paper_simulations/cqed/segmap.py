"""Section VII numerical routines: segmap."""

import numpy as np
J = np.array([[0.0, 1.0], [-1.0, 0.0]])


def _seg_integrals(gam, tau):
    x = gam * tau
    if x < 1e-4:
        e1 = tau * (1 - x / 2 + x * x / 6 - x ** 3 / 24)
        i1 = tau * tau * (0.5 - x / 6 + x * x / 24 - x ** 3 / 120)
        i2 = tau * tau * (0.5 - x / 2 + 7 * x * x / 24 - x ** 3 / 8)
    else:
        e1 = -np.expm1(-x) / gam
        i1 = (tau - e1) / gam
        i2 = (e1 + np.expm1(-2 * x) / (2 * gam)) / gam
    e2 = np.exp(-x) * e1
    return e1, e2, i1, i2


def window_params(durations, VL, VR, kappa):
    """durations: (nseg,), VL: (nP, nseg, 2), VR: (nQ, nseg, 2) real velocities.
    kappa: scalar or per-segment loss rate.
    Returns dict with A,E (nP,2), B,F (nQ,2) complex, W0 (nP,nQ) complex, c (final contraction)."""
    durations = np.asarray(durations, float)
    kaps = np.broadcast_to(np.asarray(kappa, float), durations.shape)
    VL = np.asarray(VL, float)
    VR = np.asarray(VR, float)
    nP, nQ = VL.shape[0], VR.shape[0]
    c = 1.0
    # per-path accumulators of s (sigma) and h (tau) -- h is propagated (scaled) along the way
    sigL = np.zeros((nP, 2))
    sigR = np.zeros((nQ, 2))
    tauL = np.zeros((nP, 2), complex)
    tauR = np.zeros((nQ, 2), complex)
    lnC = np.zeros((nP, nQ), complex)
    for k, tau in enumerate(durations):
        if tau <= 0:
            continue
        vl, vr = VL[:, k], VR[:, k]
        gam = kaps[k] / 2
        e1, e2, i1, i2 = _seg_integrals(gam, tau)
        decay = np.exp(-gam * tau)
        moving_l = np.any(vl != 0)
        moving_r = np.any(vr != 0)
        if moving_l or moving_r:
            # lnC update uses h at segment start (pair quantity): h0 = tauL[P] + tauR[Q]
            dv = vl[:, None, :] - vr[None, :, :]
            sv = vl[:, None, :] + vr[None, :, :]
            h0 = tauL[:, None, :] + tauR[None, :, :]
            term1 = e1 * np.einsum('pqi,pqi->pq', h0, dv)
            term2 = -0.5 * (i1 - c * c * i2) * np.einsum('pqi,pqi->pq', dv, dv)
            jsv = np.einsum('ij,pqj->pqi', J, sv)
            term3 = -0.5j * i1 * np.einsum('pqi,pqi->pq', jsv, dv)
            lnC += term1 + term2 + term3
            # s: sigma += c0 * E1 * v
            sigL += c * e1 * vl
            sigR += c * e1 * vr
            # h: decay old, add new contributions
            tauL = decay * tauL - 0.5 * (e1 - c * c * e2) * vl - 0.5j * e1 * (vl @ J.T)
            tauR = decay * tauR + 0.5 * (e1 - c * c * e2) * vr - 0.5j * e1 * (vr @ J.T)
        else:
            tauL = decay * tauL
            tauR = decay * tauR
        c *= decay
    # conversion to operator form
    m = 1 - c * c
    # s = sigL - sigR ; h = tauL + tauR
    # C' = C exp(m |s|^2/(4c^2)); h' = h + m s/(2c); s' = s/c
    s_pair = sigL[:, None, :] - sigR[None, :, :]
    lnC = lnC + m * np.einsum('pqi,pqi->pq', s_pair, s_pair) / (4 * c * c)
    # u = (s' - 2i J h')/2 = A_P + B_Q ; w = (-s' - 2iJh')/2 = E_P + F_Q
    hpL = tauL + m * sigL / (2 * c)
    hpR = tauR - m * sigR / (2 * c)
    A = 0.5 * (sigL / c) - 1j * (hpL @ J.T)
    B = 0.5 * (-sigR / c) - 1j * (hpR @ J.T)
    E = 0.5 * (-sigL / c) - 1j * (hpL @ J.T)
    F = 0.5 * (sigR / c) - 1j * (hpR @ J.T)
    u = A[:, None, :] + B[None, :, :]
    w = E[:, None, :] + F[None, :, :]
    # C'' = C' exp((i/2) u^T J w)
    lnC = lnC + 0.5j * np.einsum('pqi,ij,pqj->pq', u, J, w)
    # D(u) = exp(i w(A,B)/2) D(A) D(B);  D(-w) = exp(i w(F,E)/2) D(-F) D(-E)
    om = lambda r, s: r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    lnC = lnC + 0.5j * om(A[:, None, :], B[None, :, :]) + 0.5j * om(F[None, :, :], E[:, None, :])
    return dict(A=A, B=B, E=E, F=F, W0=np.exp(lnC), c=c)
