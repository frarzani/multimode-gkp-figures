"""Cross-check the table and figure implementations on a small set of histories.

The subset is deliberately incomplete and gives no physical noise estimates.
"""
import json
from unittest.mock import patch

import numpy as np
from am_lib import TH
import replay as sim

all_histories = TH.histories


def subset(*args, **kwargs):
    rows, info = all_histories(*args, **kwargs)
    keep = []
    for order in range(3):
        part = [(w, jumps) for w, jumps in rows if min(2, len(jumps)) == order]
        keep.extend(part[:1])
        if len(part) > 1:
            keep.append(part[-1])
    return keep, info


def check():
    cfg = dict(Nh=140, Nk=120, Np=180, pts=16, half=16, samples=100, nqf=4,
               nqp=2, seed=1, procs=1, group=True, K=200)
    ref = json.loads((sim.REFERENCE / 'cqed.json').read_text())
    d, _ = sim.al.load_design(sim.red.DESIGN)
    for dev in sim.DEVICES:
        model = sim.al.model_for(dev)
        for zero in (True, False):
            cfg['order0'] = zero
            table = sim.pipeline.run_pipeline(d, model, cfg, verbose=False)
            curves = sim.red.run_density(d, model, cfg, verbose=False)
            for key, expected in ref[dev]['order0'].items():
                if zero:
                    np.testing.assert_allclose(table[key], expected, atol=2e-10, rtol=0)
                np.testing.assert_allclose(table[key], curves[key], atol=2e-10, rtol=0)
            print(dev, 'zero events' if zero else 'restricted event histories', 'PASS', flush=True)


if __name__ == '__main__':
    with patch.object(TH, 'histories', subset):
        check()
