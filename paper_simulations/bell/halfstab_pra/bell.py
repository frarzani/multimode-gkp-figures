"""Born-sampled two-route Bell-GKP warm-up with explicit qunaught models."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import math
from typing import Mapping

import numpy as np

from .gaussian_resource import (
    EqualSqueezerCertificate,
    ResourceAnsatz,
    equal_squeezer_certificate,
)

from .finite_energy import (
    CombBasis,
    FiniteEnergyFamily,
    IntegerSupport,
    TruncatedGaussianComb,
    delta_s_from_db,
    matched_fock_damped_qunaught,
    maxime_fixed_lattice_qunaught,
)
from .lcg_backend import (
    HBAR,
    comb_state,
    cx_gate,
    data_tuple,
    linear_characteristic,
    normalize_state,
    qpqp_to_qqpp,
    qqpp_to_qpqp,
    sample_homodyne,
    sample_homodyne_inverse_cdf,
    state_from_data,
    tensor_product,
    wrap_nearest,
)


CHARACTERISTIC_ROUNDOFF_TOLERANCE = 2e-11


class BellRoute(str, Enum):
    I = "route-i"
    II = "route-ii"


class FeedforwardMode(str, Enum):
    """How continuous outcomes are represented in the displacement frame."""

    RAW = "raw"
    WRAPPED = "wrapped"


@dataclass(frozen=True)
class BellProtocolSpec:
    route: BellRoute
    first_gain: float
    second_gain: float
    first_outcome_period: float
    second_outcome_period: float
    directly_measured_coordinates: tuple[str, str]
    inherited_coordinates: tuple[str, str]


def protocol_spec(route: BellRoute | str, *, hbar: float = HBAR) -> BellProtocolSpec:
    """Return the qunaught-sensor protocol with every gain/period explicit.

    Route II's second period is the *full* qunaught period.  The legacy
    ``|g_rel| sqrt(pi hbar)`` value is half this period and aliases the two
    Bell-parity sectors.
    """

    route = BellRoute(route)
    if not math.isclose(float(hbar), HBAR, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("the PRA protocol is pinned to hbar=1")
    qunaught_period = math.sqrt(2.0 * math.pi * hbar)
    if route is BellRoute.I:
        return BellProtocolSpec(
            route=route,
            first_gain=math.sqrt(2.0),
            second_gain=math.sqrt(2.0),
            first_outcome_period=qunaught_period,
            second_outcome_period=qunaught_period,
            directly_measured_coordinates=("q0-grid", "p1-grid"),
            inherited_coordinates=("q0-q1", "p0+p1"),
        )
    return BellProtocolSpec(
        route=route,
        first_gain=math.sqrt(2.0),
        second_gain=1.0 / math.sqrt(2.0),
        first_outcome_period=qunaught_period,
        second_outcome_period=qunaught_period,
        directly_measured_coordinates=("q0-grid", "-q0+q1 parity"),
        inherited_coordinates=("p0+p1", "p0-grid"),
    )


def inherited_betas(route: BellRoute | str) -> OrderedDict[str, np.ndarray]:
    """Physical inherited displacement vectors for the selected Bell split."""

    return OrderedDict(
        (name, beta.copy())
        for name, beta in direction_betas(route).items()
        if name.startswith("inherited_")
    )


def _legacy_resource_covariance_qqpp(route: BellRoute, resource_db: float) -> np.ndarray:
    resource_db = float(resource_db)
    if not math.isfinite(resource_db):
        raise ValueError("resource_db must be finite")
    if route is BellRoute.I:
        m_qqpp = (1.0 / math.sqrt(2.0)) * np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, -2.0, 0.0, 0.0],
            ]
        )
        symplectic = qqpp_to_qpqp(m_qqpp).T
    else:
        m_qqpp = (1.0 / math.sqrt(2.0)) * np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 1.0, -1.0],
            ]
        )
        symplectic = qqpp_to_qpqp(m_qqpp)
    r = resource_db * math.log(10.0) / 20.0
    single = (HBAR / 2.0) * np.diag([math.exp(2.0 * r), math.exp(-2.0 * r)])
    covariance0 = np.zeros((4, 4), dtype=float)
    covariance0[:2, :2] = single
    covariance0[2:, 2:] = single
    covariance_qpqp = symplectic @ covariance0 @ symplectic.T
    return qpqp_to_qqpp(covariance_qpqp)


def resource_certificate(
    route: BellRoute | str,
    resource_db: float,
) -> EqualSqueezerCertificate:
    """Return the Theorem-1 certificate derived from inherited physical betas."""

    resource_db = float(resource_db)
    if not math.isfinite(resource_db):
        raise ValueError("resource_db must be finite")
    delta = 10.0 ** (-resource_db / 20.0)
    return equal_squeezer_certificate(
        np.asarray(tuple(inherited_betas(route).values())),
        delta,
        hbar=HBAR,
        ordering="qqpp",
    )


def resource_covariance_qqpp(
    route: BellRoute | str,
    resource_db: float,
    resource_ansatz: ResourceAnsatz | str = ResourceAnsatz.LEGACY_MTILDE,
) -> np.ndarray:
    route = BellRoute(route)
    resource_ansatz = ResourceAnsatz(resource_ansatz)
    if resource_ansatz is ResourceAnsatz.LEGACY_MTILDE:
        return _legacy_resource_covariance_qqpp(route, resource_db)
    return resource_certificate(route, resource_db).covariance.copy()


def _resource_data(
    route: BellRoute,
    resource_db: float,
    resource_ansatz: ResourceAnsatz | str = ResourceAnsatz.LEGACY_MTILDE,
):
    covariance = qqpp_to_qpqp(
        resource_covariance_qqpp(route, resource_db, resource_ansatz)
    )
    return (
        np.zeros((1, 4), dtype=float),
        covariance[None, :, :],
        np.array([0.0 + 0.0j]),
        1,
    )


def sensor_model(
    family: FiniteEnergyFamily | str,
    *,
    sensor_db: float,
    basis: CombBasis | str,
):
    family = FiniteEnergyFamily(family)
    delta_s = delta_s_from_db(sensor_db)
    if family is FiniteEnergyFamily.FIXED_LATTICE_GAUSSIAN_ENVELOPE:
        return maxime_fixed_lattice_qunaught(delta_s=delta_s, basis=basis, hbar=HBAR)
    return matched_fock_damped_qunaught(delta_s=delta_s, basis=basis, hbar=HBAR)


def direction_betas(route: BellRoute | str) -> OrderedDict[str, np.ndarray]:
    """Route-adapted directions in public ``(q0,q1,p0,p1)`` ordering."""

    route = BellRoute(route)
    stabilizer_frequency = 2.0 * math.sqrt(math.pi / HBAR)
    parity_frequency = math.sqrt(math.pi / HBAR)
    if route is BellRoute.I:
        return OrderedDict(
            (
                ("inherited_q0_minus_q1", parity_frequency * np.array([1.0, -1.0, 0.0, 0.0])),
                ("inherited_p0_plus_p1", parity_frequency * np.array([0.0, 0.0, 1.0, 1.0])),
                ("enforced_q0_grid", stabilizer_frequency * np.array([1.0, 0.0, 0.0, 0.0])),
                ("enforced_p1_grid", stabilizer_frequency * np.array([0.0, 0.0, 0.0, 1.0])),
            )
        )
    return OrderedDict(
        (
            ("inherited_p0_plus_p1", parity_frequency * np.array([0.0, 0.0, 1.0, 1.0])),
            ("inherited_p0_grid", stabilizer_frequency * np.array([0.0, 0.0, 1.0, 0.0])),
            # q1-grid is a derived generator of {q0-grid, -q0+q1 parity}; the
            # physical first sensor measures q0, not q1.
            ("enforced_q1_grid_derived", stabilizer_frequency * np.array([0.0, 1.0, 0.0, 0.0])),
            ("enforced_minus_q0_plus_q1", parity_frequency * np.array([-1.0, 1.0, 0.0, 0.0])),
        )
    )


def common_bell_betas() -> OrderedDict[str, np.ndarray]:
    """One common Bell Hamiltonian generator set used for both routes."""

    route_i = direction_betas(BellRoute.I)
    return OrderedDict(
        (
            ("q0_grid", route_i["enforced_q0_grid"]),
            ("p1_grid", route_i["enforced_p1_grid"]),
            ("q0_minus_q1", route_i["inherited_q0_minus_q1"]),
            ("p0_plus_p1", route_i["inherited_p0_plus_p1"]),
        )
    )


def directional_db(chi: complex, beta: np.ndarray) -> float:
    value = complex(chi)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError("chi must have finite real and imaginary components")
    magnitude = abs(value)
    if magnitude > 1.0 + CHARACTERISTIC_ROUNDOFF_TOLERANCE:
        raise ValueError(
            "characteristic magnitude exceeds the physical domain: "
            f"|chi|={magnitude!r} > 1 + {CHARACTERISTIC_ROUNDOFF_TOLERANCE!r}"
        )
    # Values in this declared band can arise from floating-point roundoff at
    # the ideal |chi|=1 boundary.  No larger nonphysical value is clamped.
    if magnitude > 1.0:
        magnitude = 1.0
    magnitude = max(magnitude, 1e-300)
    denominator = float(np.asarray(beta) @ np.asarray(beta)) * HBAR / 2.0
    delta_sq = -2.0 * math.log(magnitude) / denominator
    return -10.0 * math.log10(max(delta_sq, 1e-300))


def vacuum_bell_cost() -> float:
    return float(
        sum(
            1.0 - math.exp(-HBAR * float(beta @ beta) / 4.0)
            for beta in common_bell_betas().values()
        )
    )


def bell_cost(common_characteristics: Mapping[str, complex]) -> float:
    return float(
        sum(1.0 - complex(common_characteristics[name]).real for name in common_bell_betas())
    )


def marek_db_from_cost(cost: float) -> float:
    cost = float(cost)
    if not math.isfinite(cost):
        raise ValueError("Marek cost must be finite")
    if cost <= 0.0:
        raise ValueError("Marek cost must be strictly positive")
    return -10.0 * math.log10(cost / vacuum_bell_cost())


@dataclass
class BellShot:
    state: object
    route: BellRoute
    family: FiniteEnergyFamily
    resource_ansatz: ResourceAnsatz
    resource_db: float
    sensor_db: float
    seed: int
    outcomes: dict[str, float]
    frame_outcomes: dict[str, float]
    uniforms: dict[str, float]
    sampler_diagnostics: dict[str, dict[str, object]]
    displacement_qqpp: np.ndarray
    route_characteristics: OrderedDict[str, complex]
    common_characteristics: OrderedDict[str, complex]

    @property
    def common_cost(self) -> float:
        return bell_cost(self.common_characteristics)


class BellTrajectoryEngine:
    """Reusable physical state data for one Bell campaign cell."""

    def __init__(
        self,
        *,
        route: BellRoute | str,
        family: FiniteEnergyFamily | str,
        resource_db: float,
        sensor_db: float,
        kmax: int,
        resource_ansatz: ResourceAnsatz | str = ResourceAnsatz.LEGACY_MTILDE,
        feedforward: FeedforwardMode | str = FeedforwardMode.RAW,
        sampler: str = "inverse-cdf",
        rejection_method: str = "normal",
    ) -> None:
        self.route = BellRoute(route)
        self.family = FiniteEnergyFamily(family)
        self.resource_ansatz = ResourceAnsatz(resource_ansatz)
        self.resource_db = float(resource_db)
        self.sensor_db = float(sensor_db)
        self.kmax = int(kmax)
        self.feedforward = FeedforwardMode(feedforward)
        if sampler not in {"inverse-cdf", "rejection"}:
            raise ValueError("sampler must be 'inverse-cdf' or 'rejection'")
        self.sampler = sampler
        self.rejection_method = str(rejection_method)
        self.protocol = protocol_spec(self.route)
        support = IntegerSupport(self.kmax)
        p_comb = TruncatedGaussianComb(
            sensor_model(self.family, sensor_db=self.sensor_db, basis=CombBasis.P),
            support,
        )
        q_comb = TruncatedGaussianComb(
            sensor_model(self.family, sensor_db=self.sensor_db, basis=CombBasis.Q),
            support,
        )
        self.resource_data = _resource_data(
            self.route, self.resource_db, self.resource_ansatz
        )
        self.p_sensor_data = data_tuple(comb_state(p_comb), copy=True)
        self.q_sensor_data = data_tuple(comb_state(q_comb), copy=True)

    def _frame_value(self, raw: float, period: float) -> float:
        if self.feedforward is FeedforwardMode.RAW:
            return float(raw)
        return wrap_nearest(raw, period)

    def _sample_or_force(
        self,
        state,
        *,
        mode: int,
        angle: float,
        seed: int,
        uniform: float,
        forced: float | None,
    ) -> tuple[float, dict[str, object]]:
        if forced is not None:
            return float(forced), {"sampler": "forced-transcript", "uniform": uniform}
        if self.sampler == "inverse-cdf":
            return sample_homodyne_inverse_cdf(
                state,
                mode=mode,
                angle=angle,
                uniform=uniform,
            )
        value, rejects = sample_homodyne(
            state,
            mode=mode,
            angle=angle,
            seed=seed,
            rejection_method=self.rejection_method,
        )
        return value, {
            "sampler": "lcg-rejection-diagnostic",
            "uniform": uniform,
            "rejection_count": rejects,
            "proposal_dominance_audited": False,
        }

    def run(
        self,
        seed: int,
        *,
        forced_outcomes: tuple[float, float] | None = None,
    ) -> BellShot:
        forced_first = None if forced_outcomes is None else float(forced_outcomes[0])
        forced_second = None if forced_outcomes is None else float(forced_outcomes[1])
        if self.route is BellRoute.I:
            return self._run_route_i(seed, forced_first, forced_second)
        return self._run_route_ii(seed, forced_first, forced_second)

    def _finish(
        self,
        state,
        *,
        seed: int,
        outcomes: dict[str, float],
        frame_outcomes: dict[str, float],
        displacement: np.ndarray,
        uniforms: dict[str, float],
        sampler_diagnostics: dict[str, dict[str, object]],
    ) -> BellShot:
        route_chi = OrderedDict(
            (name, linear_characteristic(state, beta))
            for name, beta in direction_betas(self.route).items()
        )
        common_chi = OrderedDict()
        for name, beta in common_bell_betas().items():
            common_chi[name] = linear_characteristic(state, beta)
        return BellShot(
            state=state,
            route=self.route,
            family=self.family,
            resource_ansatz=self.resource_ansatz,
            resource_db=self.resource_db,
            sensor_db=self.sensor_db,
            seed=int(seed),
            outcomes=outcomes,
            frame_outcomes=frame_outcomes,
            uniforms=uniforms,
            sampler_diagnostics=sampler_diagnostics,
            displacement_qqpp=np.asarray(displacement, dtype=float),
            route_characteristics=route_chi,
            common_characteristics=common_chi,
        )

    def _run_route_i(self, seed: int, first: float | None, second: float | None) -> BellShot:
        uniforms_array = np.random.default_rng(int(seed)).random(2)
        u_q, u_p = (float(uniforms_array[0]), float(uniforms_array[1]))
        state = state_from_data(tensor_product(self.resource_data, self.p_sensor_data), num_modes=3)
        state.apply_symplectic(
            cx_gate(gain=self.protocol.first_gain, control=0, target=2, total_modes=3)
        )
        m_q, diagnostic_q = self._sample_or_force(
            state, mode=2, angle=0.0, seed=int(seed), uniform=u_q, forced=first
        )
        state.post_select_homodyne(mode=2, angle=0.0, result=m_q)
        normalize_state(state, label="route-I first homodyne")

        state = state_from_data(
            tensor_product(data_tuple(state), self.q_sensor_data),
            num_modes=3,
        )
        state.apply_symplectic(
            cx_gate(gain=self.protocol.second_gain, control=2, target=1, total_modes=3)
        )
        m_p, diagnostic_p = self._sample_or_force(
            state,
            mode=2,
            angle=math.pi / 2.0,
            seed=int(seed) + 1,
            uniform=u_p,
            forced=second,
        )
        state.post_select_homodyne(mode=2, angle=math.pi / 2.0, result=m_p)
        normalize_state(state, label="route-I second homodyne")

        w_q = self._frame_value(m_q, self.protocol.first_outcome_period)
        w_p = self._frame_value(m_p, self.protocol.second_outcome_period)
        c_q = w_q / self.protocol.first_gain
        c_p = w_p / self.protocol.second_gain
        displacement = np.array([-c_q, -c_q, -c_p, +c_p], dtype=float)
        state.apply_displacement(qqpp_to_qpqp(displacement))
        normalize_state(state, label="route-I feedforward")
        return self._finish(
            state,
            seed=seed,
            outcomes={"m_q": m_q, "m_p": m_p},
            frame_outcomes={"m_q": w_q, "m_p": w_p},
            displacement=displacement,
            uniforms={"m_q": u_q, "m_p": u_p},
            sampler_diagnostics={"m_q": diagnostic_q, "m_p": diagnostic_p},
        )

    def _run_route_ii(self, seed: int, first: float | None, second: float | None) -> BellShot:
        uniforms_array = np.random.default_rng(int(seed)).random(2)
        u_q0, u_rel = (float(uniforms_array[0]), float(uniforms_array[1]))
        state = state_from_data(tensor_product(self.resource_data, self.p_sensor_data), num_modes=3)
        state.apply_symplectic(
            cx_gate(gain=self.protocol.first_gain, control=0, target=2, total_modes=3)
        )
        m_q0, diagnostic_q0 = self._sample_or_force(
            state,
            mode=2,
            angle=0.0,
            seed=int(seed),
            uniform=u_q0,
            forced=first,
        )
        state.post_select_homodyne(mode=2, angle=0.0, result=m_q0)
        normalize_state(state, label="route-II first homodyne")
        w_q0 = self._frame_value(m_q0, self.protocol.first_outcome_period)
        c_q0 = w_q0 / self.protocol.first_gain
        first_displacement = np.array([-c_q0, 0.0, 0.0, 0.0], dtype=float)
        state.apply_displacement(qqpp_to_qpqp(first_displacement))
        normalize_state(state, label="route-II first feedforward")

        state = state_from_data(
            tensor_product(data_tuple(state), self.p_sensor_data),
            num_modes=3,
        )
        state.apply_symplectic(
            cx_gate(gain=-self.protocol.second_gain, control=0, target=2, total_modes=3)
        )
        state.apply_symplectic(
            cx_gate(gain=+self.protocol.second_gain, control=1, target=2, total_modes=3)
        )
        m_rel, diagnostic_rel = self._sample_or_force(
            state,
            mode=2,
            angle=0.0,
            seed=int(seed) + 1,
            uniform=u_rel,
            forced=second,
        )
        state.post_select_homodyne(mode=2, angle=0.0, result=m_rel)
        normalize_state(state, label="route-II second homodyne")
        w_rel = self._frame_value(m_rel, self.protocol.second_outcome_period)
        c_rel = w_rel / self.protocol.second_gain
        second_displacement = np.array([0.0, -c_rel, 0.0, 0.0], dtype=float)
        state.apply_displacement(qqpp_to_qpqp(second_displacement))
        normalize_state(state, label="route-II second feedforward")
        displacement = first_displacement + second_displacement
        return self._finish(
            state,
            seed=seed,
            outcomes={"m_q0": m_q0, "m_rel": m_rel},
            frame_outcomes={"m_q0": w_q0, "m_rel": w_rel},
            displacement=displacement,
            uniforms={"m_q0": u_q0, "m_rel": u_rel},
            sampler_diagnostics={"m_q0": diagnostic_q0, "m_rel": diagnostic_rel},
        )

    def exact_born_characteristics(
        self,
        betas: Mapping[str, np.ndarray] | None = None,
    ) -> OrderedDict[str, complex]:
        """Exact finite-``kmax`` Born referee for registered directions.

        Both homodynes are deferred and their raw-feedforward phases are
        inserted as sensor characteristic coordinates.  For every registered
        target beta the wrapped and raw frames coincide because the phase over
        one declared sensor period is an integer multiple of ``2*pi``.
        """

        if betas is None:
            betas = direction_betas(self.route)
        if self.route is BellRoute.I:
            return self._route_i_exact_born_characteristics(betas)
        return self._route_ii_exact_born_characteristics(betas)

    def _route_i_exact_born_characteristics(
        self,
        betas: Mapping[str, np.ndarray],
    ) -> OrderedDict[str, complex]:
        data = tensor_product(self.resource_data, self.p_sensor_data)
        data = tensor_product(data, self.q_sensor_data)
        state = state_from_data(data, num_modes=4)
        state.apply_symplectic(
            cx_gate(gain=self.protocol.first_gain, control=0, target=2, total_modes=4)
        )
        state.apply_symplectic(
            cx_gate(gain=self.protocol.second_gain, control=3, target=1, total_modes=4)
        )
        targets = OrderedDict()
        for name, beta in betas.items():
            q0, q1, p0, p1 = np.asarray(beta, dtype=float)
            a_q = -(q0 + q1) / self.protocol.first_gain
            a_p = (-p0 + p1) / self.protocol.second_gain
            q_turns = a_q * self.protocol.first_outcome_period / (2.0 * math.pi)
            p_turns = a_p * self.protocol.second_outcome_period / (2.0 * math.pi)
            if not (
                math.isclose(q_turns, round(q_turns), abs_tol=1e-12)
                and math.isclose(p_turns, round(p_turns), abs_tol=1e-12)
            ):
                raise RuntimeError(f"{name} is not dual to the declared feedforward periods")
            beta_extended = np.array([q0, q1, a_q, 0.0, p0, p1, 0.0, a_p])
            targets[name] = linear_characteristic(state, beta_extended)
        return targets

    def _route_ii_exact_born_characteristics(
        self,
        betas: Mapping[str, np.ndarray],
    ) -> OrderedDict[str, complex]:
        data = tensor_product(self.resource_data, self.p_sensor_data)
        data = tensor_product(data, self.p_sensor_data)
        state = state_from_data(data, num_modes=4)
        state.apply_symplectic(
            cx_gate(gain=self.protocol.first_gain, control=0, target=2, total_modes=4)
        )
        state.apply_symplectic(
            cx_gate(gain=-self.protocol.second_gain, control=0, target=3, total_modes=4)
        )
        state.apply_symplectic(
            cx_gate(gain=+self.protocol.second_gain, control=1, target=3, total_modes=4)
        )
        targets = OrderedDict()
        for name, beta in betas.items():
            q0, q1, p0, p1 = np.asarray(beta, dtype=float)
            a0 = -(q0 + q1) / self.protocol.first_gain
            a1 = -q1 / self.protocol.second_gain
            n0 = a0 * self.protocol.first_outcome_period / (2.0 * math.pi)
            n1 = a1 * self.protocol.second_outcome_period / (2.0 * math.pi)
            if not (
                math.isclose(n0, round(n0), abs_tol=1e-12)
                and math.isclose(n1, round(n1), abs_tol=1e-12)
            ):
                raise RuntimeError(f"{name} is not dual to the declared feedforward periods")
            beta_extended = np.array([q0, q1, a0, a1, p0, p1, 0.0, 0.0])
            targets[name] = linear_characteristic(state, beta_extended)
        return targets
