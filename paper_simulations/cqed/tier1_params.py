"""Section VII numerical routines: tier1 params."""

from dataclasses import dataclass, field
import math
WANG = dict(native=(280.0, 320.0), squeeze=(200.0, 280.0), beam_splitter=(170.0, 170.0))


def wang_excess(kind):
    return 0.5 * sum(1 / p - 1 / n for p, n in zip(WANG[kind], WANG['native']))
KAPPA_SQ_EXTRA = wang_excess('squeeze')            # 1/1066.7 us
KAPPA_BS_EXTRA = wang_excess('beam_splitter')      # 1/394.6 us


@dataclass
class Tier1:
    device: str
    T1q: float
    T2Eq: float
    nth: float
    T1c: float
    reset_us: float
    p_g: float
    p_e: float
    # switches (all on = Tier 1 headline; the P1 regression switches the new terms off)
    transmon_relax: bool = True
    thermal_in_gates: bool = True
    dephasing: bool = True
    pump_loss: bool = True
    reset_failure: bool = True
    idle_discard: bool = True
    initial_reset: bool = True
    terminal_reset: bool = True
    cavity_loss: bool = True
    seed_pump: str = 'squeezed'          # 'squeezed' (Phases A-C) or 'all' (pilot reading, variation row)
    extra: dict = field(default_factory=dict)

    @property
    def gdn(self):
        return 1 / self.T1q if self.transmon_relax else 0.0

    @property
    def gup(self):
        return self.nth / self.T1q if self.thermal_in_gates else 0.0

    @property
    def Tphi(self):
        rate = 1 / self.T2Eq - (1 + self.nth) / (2 * self.T1q)
        return math.inf if rate <= 0 else 1 / rate

    @property
    def gz(self):
        return 1 / (2 * self.Tphi) if self.dephasing else 0.0

    @property
    def kappa(self):
        return 1 / self.T1c if self.cavity_loss else 0.0

    @property
    def kappa_sq(self):
        return KAPPA_SQ_EXTRA if self.pump_loss else 0.0

    @property
    def kappa_bs(self):
        return KAPPA_BS_EXTRA if self.pump_loss else 0.0

    @property
    def kappa_sq_wait(self):
        """Pump-induced excess on a cavity that waits while another cavity's seed is squeezed."""
        assert self.seed_pump in ('squeezed', 'all'), self.seed_pump
        return self.kappa_sq if self.seed_pump == 'all' else 0.0

    @property
    def pg(self):
        return self.p_g if self.reset_failure else 0.0

    @property
    def pe(self):
        return self.p_e if self.reset_failure else 0.0

    @property
    def gup_idle(self):
        """Thermal excitation rate used for the idle-window discard (always the physical rate when switched on)."""
        return self.nth / self.T1q if self.idle_discard else 0.0

    def initial_reset_discard(self):
        """Discarded probability of the initial reset, the transmon starting in thermal equilibrium."""
        if not (self.initial_reset and self.reset_failure):
            return 0.0
        pe_th = self.nth / (1 + self.nth)
        return (1 - pe_th) * self.p_g + pe_th * self.p_e

    def kept_weights(self):
        return (1 - self.pg, 1 - self.pe)

    def describe(self):
        return dict(device=self.device, gamma_down=self.gdn, gamma_up=self.gup, gamma_z=self.gz, T_phi=self.Tphi,
                    kappa=self.kappa, kappa_sq_extra=self.kappa_sq, kappa_bs_extra=self.kappa_bs,
                    kappa_sq_extra_waiting_cavities=self.kappa_sq_wait, seed_pump=self.seed_pump,
                    reset_us=self.reset_us, p_g=self.pg, p_e=self.pe, idle_gamma_up=self.gup_idle,
                    switches=dict(transmon_relax=self.transmon_relax, thermal_in_gates=self.thermal_in_gates,
                                  dephasing=self.dephasing, pump_loss=self.pump_loss, reset_failure=self.reset_failure,
                                  idle_discard=self.idle_discard, initial_reset=self.initial_reset,
                                  terminal_reset=self.terminal_reset, cavity_loss=self.cavity_loss))


def device(name, **switches):
    base = {
        'Nord': dict(T1q=72.0, T2Eq=47.0, nth=0.005, T1c=360.0, reset_us=1.0, p_g=6e-5, p_e=1.95e-2),
        'Yale': dict(T1q=280.0, T2Eq=238.0, nth=0.043, T1c=606.0, reset_us=2.78, p_g=6e-4, p_e=1.2e-2),
    }[name]
    return Tier1(device=name, **base, **switches)
