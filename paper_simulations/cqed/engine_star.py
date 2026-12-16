"""Section VII numerical routines: engine star."""

import numpy as np
from fockops import loss, gaussian_cov_after_squeeze_loss, loss_cov, FastDisp
_fd_cache = {}


def fastdisp(N, extra):
    if (N, extra) not in _fd_cache:
        _fd_cache[(N, extra)] = FastDisp(N, extra)
    return _fd_cache[(N, extra)]
from segmap import window_params
SQ_RATE = 0.12


class Loss:
    """Amplitude damping at rate kappa on every cavity (optionally an extra output loss eta)."""

    def __init__(self, kappa, out_eta=1.0):
        self.kappa, self.out_eta = kappa, out_eta

    def seed_cov(self, direction, r, dur, t_wait=0.0):
        # loss acting on vacuum before the squeeze leaves it unchanged
        V, _ = gaussian_cov_after_squeeze_loss(0.5 * np.eye(2), direction, r, SQ_RATE, self.kappa)
        return V

    def idle_cov(self, V, t):
        return loss_cov(V, np.exp(-self.kappa * t))

    def idle_op(self, rho, t):
        return loss(rho, np.exp(-self.kappa * t))

    def window(self, durs, VL, VR, final_out=False):
        kaps = np.full(len(durs), self.kappa)
        if final_out and self.out_eta < 1:
            durs = np.r_[durs, 1.0]
            VL = np.concatenate([VL, np.zeros((VL.shape[0], 1, 2))], axis=1)
            VR = np.concatenate([VR, np.zeros((VR.shape[0], 1, 2))], axis=1)
            kaps = np.r_[kaps, -np.log(self.out_eta)]
        return window_params(durs, VL, VR, kaps)

    def shared_op(self, X, pr):
        return loss(X, pr['c'] ** 2)

    def shared_cov(self, V, pr):
        return loss_cov(V, pr['c'] ** 2)
