"""Section VII numerical routines: noise tools."""

import numpy as np
from common12 import L
PI_TIME = 0.024
SQ_RATE = 0.12


def native_general(c, name='circuit'):
    """Native event list for any gate list of stareng (no unconditional displacement).  Same synthesis of a
    Pauli-controlled displacement as base_loss/circuits.py; transmon z rotations are frame updates (no duration)."""
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]], complex)
    rx = lambda t: np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * X
    ry = lambda t: np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * Y

    def force(events, mode, disp, size, basis):
        if size < 1e-14:
            return
        pre, post = (ry(-np.pi / 2), ry(np.pi / 2)) if basis == 'X' else (rx(np.pi / 2), rx(-np.pi / 2))
        half = size / (2 * L)
        disp = np.array(disp, float)
        events += [dict(kind='rot', U=pre, dur=0.012), dict(kind='force', mode=mode, disp=disp / 2, dur=half),
                   dict(kind='rot', U=rx(np.pi), dur=PI_TIME), dict(kind='force', mode=mode, disp=-disp / 2, dur=half),
                   dict(kind='rot', U=rx(np.pi), dur=PI_TIME), dict(kind='rot', U=post, dur=0.012)]

    def seq(gates, j):
        ev = []
        for kind, v in gates:
            if kind == 'R':
                ev.append(dict(kind='rot', U=ry(-2 * v), dur=2 * abs(v) * PI_TIME / np.pi))
            elif kind == 'RX':
                ev.append(dict(kind='rot', U=rx(-2 * v), dur=2 * abs(v) * PI_TIME / np.pi))
            elif kind == 'RZ':
                ev.append(dict(kind='rot', U=np.diag([np.exp(1j * v), np.exp(-1j * v)]), dur=0.0))
            elif kind in ('S', 'SY'):
                force(ev, 0, [-v, 0.], abs(v), 'X' if kind == 'S' else 'Y')
            elif kind == 'T':
                d = v * L / 2
                force(ev, j, [0., d] if j == 0 else [d, 0.], abs(d), 'X')
            elif kind in ('K', 'KX'):
                force(ev, j, [-v, 0.] if j == 0 else [0., v], abs(v), 'Y' if kind == 'K' else 'X')
            else:
                raise ValueError(f"gate {kind} has no native synthesis here")
        return ev
    seeds = []
    for j in range(4):
        db = c.hub_db if j == 0 else c.leaf_db
        r = db * np.log(10) / 20
        seeds.append(dict(mode=j, direction='p' if j == 0 else 'q', r=r, dur=r / SQ_RATE))
    ladders = [seq(c.hub, 0)] + [seq(c.leaf, j) for j in (1, 2, 3)]
    return dict(name=name, seeds=seeds, ladders=ladders, reset=0.8)
