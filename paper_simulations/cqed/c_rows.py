"""Noise settings for the selected SUM circuits."""

import math
from tier1_params import device
VARIANTS = {'headline': {}}


def model_for(dev, variant):
    return device(dev, **VARIANTS[variant])


def _quiet():
    """The noiseless model of the library's noiseless evaluations (a3_sbs_library.quiet)."""
    from tier1_params import Tier1
    return Tier1(device='quiet', T1q=math.inf, T2Eq=math.inf, nth=0.0, T1c=math.inf, reset_us=0.0, p_g=0.0, p_e=0.0,
                 transmon_relax=False, thermal_in_gates=False, dephasing=False, pump_loss=False, reset_failure=False,
                 idle_discard=False, initial_reset=False, terminal_reset=False, cavity_loss=False)
