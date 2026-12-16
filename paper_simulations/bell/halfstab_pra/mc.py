"""Resumable trajectory shards and statistics for the Bell Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Iterable, Mapping

import numpy as np

from .bell import (
    BellRoute,
    BellShot,
    BellTrajectoryEngine,
    FeedforwardMode,
    common_bell_betas,
    direction_betas,
    directional_db,
    marek_db_from_cost,
    vacuum_bell_cost,
)
from .finite_energy import FiniteEnergyFamily
from .gaussian_resource import ResourceAnsatz


SCHEMA = "bell-born-mc-cell-v2"


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def semantic_seed(master_seed: int, *coordinates: object) -> int:
    """Stable seed independent of worker count, task order, and sensor family."""

    payload = {"master_seed": int(master_seed), "coordinates": list(coordinates)}
    return int.from_bytes(hashlib.sha256(canonical_json(payload).encode()).digest()[:8], "big")


def _complex_pair(value: complex) -> list[float]:
    value = complex(value)
    return [float(value.real), float(value.imag)]


def _from_pair(value) -> complex:
    return complex(float(value[0]), float(value[1]))


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class VectorMoments:
    names: tuple[str, ...]
    count: int = 0
    sum_xy: np.ndarray | None = None
    sum_outer: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = len(self.names)
        if self.sum_xy is None:
            self.sum_xy = np.zeros((n, 2), dtype=float)
        if self.sum_outer is None:
            self.sum_outer = np.zeros((n, 2, 2), dtype=float)

    def add(self, values: Mapping[str, complex]) -> None:
        xy = np.asarray([_complex_pair(values[name]) for name in self.names], dtype=float)
        self.count += 1
        self.sum_xy += xy
        self.sum_outer += np.einsum("ni,nj->nij", xy, xy)

    def mean(self) -> np.ndarray:
        return self.sum_xy / max(1, self.count)

    def sample_covariance(self) -> np.ndarray:
        if self.count < 2:
            return np.full_like(self.sum_outer, np.inf)
        mean = self.mean()
        return (
            self.sum_outer - self.count * np.einsum("ni,nj->nij", mean, mean)
        ) / (self.count - 1)


@dataclass
class ScalarMoments:
    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0

    def add(self, value: float) -> None:
        value = float(value)
        self.count += 1
        self.total += value
        self.total_sq += value * value

    def mean(self) -> float:
        return self.total / max(1, self.count)

    def variance(self) -> float:
        if self.count < 2:
            return math.inf
        return max(0.0, (self.total_sq - self.count * self.mean() ** 2) / (self.count - 1))


def shot_record(shot: BellShot, *, shot_index: int, runtime_seconds: float) -> dict[str, object]:
    return {
        "shot_index": int(shot_index),
        "seed": int(shot.seed),
        "resource_ansatz": shot.resource_ansatz.value,
        "uniforms": shot.uniforms,
        "outcomes": shot.outcomes,
        "frame_outcomes": shot.frame_outcomes,
        "displacement_qqpp": shot.displacement_qqpp.tolist(),
        "route_characteristics": {
            name: _complex_pair(value) for name, value in shot.route_characteristics.items()
        },
        "common_characteristics": {
            name: _complex_pair(value) for name, value in shot.common_characteristics.items()
        },
        "common_cost": float(shot.common_cost),
        "sampler_diagnostics": shot.sampler_diagnostics,
        "runtime_seconds": float(runtime_seconds),
    }


def _metric_summary(
    moments: VectorMoments,
    betas: Mapping[str, np.ndarray],
    exact: Mapping[str, complex],
) -> dict[str, object]:
    mean_xy = moments.mean()
    covariance = moments.sample_covariance()
    out: dict[str, object] = {}
    for index, name in enumerate(moments.names):
        mean = complex(*mean_xy[index])
        exact_value = complex(exact[name])
        sample_cov = covariance[index]
        mean_cov = sample_cov / moments.count
        radius = abs(mean)
        if 0.0 < radius < 1.0 and np.isfinite(mean_cov).all():
            gradient = (
                10.0
                / (math.log(10.0) * (-math.log(radius)) * radius**2)
                * np.array([mean.real, mean.imag])
            )
            db_se = math.sqrt(max(0.0, float(gradient @ mean_cov @ gradient)))
        else:
            db_se = math.inf
        out[name] = {
            "mean_characteristic": _complex_pair(mean),
            "exact_characteristic": _complex_pair(exact_value),
            "complex_error": _complex_pair(mean - exact_value),
            "sample_covariance_re_im": sample_cov.tolist(),
            "mean_covariance_re_im": mean_cov.tolist(),
            "se_re_im": [
                math.sqrt(max(0.0, float(mean_cov[0, 0]))),
                math.sqrt(max(0.0, float(mean_cov[1, 1]))),
            ],
            "directional_db": directional_db(mean, betas[name]),
            "exact_directional_db": directional_db(exact_value, betas[name]),
            "directional_db_se_delta": db_se,
            "pointwise_95_half_width_db": 1.959963984540054 * db_se,
        }
    return out


def _exact_component_gate(
    metrics: Mapping[str, Mapping[str, object]],
    *,
    metric_group: str,
    z_value: float,
    absolute_tolerance: float,
) -> tuple[bool, float, dict[str, object]]:
    passed = True
    max_studentized = 0.0
    maximum_residual_component: dict[str, object] | None = None
    for metric_name, metric in metrics.items():
        error = metric["complex_error"]
        se = metric["se_re_im"]
        for component in range(2):
            standard_error = float(se[component])
            z_times_standard_error = z_value * standard_error
            threshold = z_times_standard_error + absolute_tolerance
            absolute_residual = abs(float(error[component]))
            passed = passed and absolute_residual <= threshold
            candidate = {
                "metric_group": metric_group,
                "metric": metric_name,
                "component": "real" if component == 0 else "imaginary",
                "absolute_residual": absolute_residual,
                "standard_error": standard_error,
                "z_multiplier": float(z_value),
                "z_times_standard_error": z_times_standard_error,
                "absolute_tolerance": float(absolute_tolerance),
                "component_threshold": threshold,
            }
            if (
                maximum_residual_component is None
                or absolute_residual
                > float(maximum_residual_component["absolute_residual"])
            ):
                maximum_residual_component = candidate
            if standard_error > 0.0:
                max_studentized = max(
                    max_studentized,
                    absolute_residual / standard_error,
                )
            elif absolute_residual > absolute_tolerance:
                max_studentized = max(
                    max_studentized,
                    absolute_residual / max(absolute_tolerance, np.finfo(float).tiny),
                )
    if maximum_residual_component is None:
        raise RuntimeError(f"exact-component gate received no {metric_group} metrics")
    return passed, max_studentized, maximum_residual_component


def summarize_records(
    records: Iterable[Mapping[str, object]],
    *,
    route: BellRoute,
    exact_route: Mapping[str, complex],
    exact_common: Mapping[str, complex],
    exact_gate_z: float,
    exact_absolute_tolerance: float,
) -> dict[str, object]:
    records = list(records)
    route_betas = direction_betas(route)
    common_betas = common_bell_betas()
    route_moments = VectorMoments(tuple(route_betas))
    common_moments = VectorMoments(tuple(common_betas))
    cost_moments = ScalarMoments()
    runtimes = []
    max_sampler_imaginary = 0.0
    minimum_sampler_density = math.inf
    for record in records:
        route_moments.add(
            {name: _from_pair(value) for name, value in record["route_characteristics"].items()}
        )
        common_moments.add(
            {name: _from_pair(value) for name, value in record["common_characteristics"].items()}
        )
        cost_moments.add(float(record["common_cost"]))
        runtimes.append(float(record["runtime_seconds"]))
        for diagnostic in record["sampler_diagnostics"].values():
            max_sampler_imaginary = max(
                max_sampler_imaginary,
                abs(float(diagnostic.get("max_imaginary_cdf", 0.0))),
                abs(float(diagnostic.get("max_imaginary_density", 0.0))),
            )
            minimum_sampler_density = min(
                minimum_sampler_density,
                float(diagnostic.get("minimum_density", math.inf)),
            )
    route_metrics = _metric_summary(route_moments, route_betas, exact_route)
    common_metrics = _metric_summary(common_moments, common_betas, exact_common)
    gate_route, student_route, maximum_route = _exact_component_gate(
        route_metrics,
        metric_group="route_metrics",
        z_value=exact_gate_z,
        absolute_tolerance=exact_absolute_tolerance,
    )
    gate_common, student_common, maximum_common = _exact_component_gate(
        common_metrics,
        metric_group="common_bell_metrics",
        z_value=exact_gate_z,
        absolute_tolerance=exact_absolute_tolerance,
    )
    maximum_component = max(
        (maximum_route, maximum_common),
        key=lambda item: float(item["absolute_residual"]),
    )
    cost_mean = cost_moments.mean()
    cost_se = math.sqrt(cost_moments.variance() / cost_moments.count)
    exact_cost = float(sum(1.0 - complex(exact_common[name]).real for name in common_betas))
    marek_se = 10.0 / (math.log(10.0) * cost_mean) * cost_se
    all_half_widths = [
        float(metric["pointwise_95_half_width_db"])
        for metric in route_metrics.values()
    ] + [
        float(metric["pointwise_95_half_width_db"])
        for metric in common_metrics.values()
    ] + [1.959963984540054 * marek_se]
    return {
        "shots": len(records),
        "route_metrics": route_metrics,
        "common_bell_metrics": common_metrics,
        "common_bell_scalar": {
            "mean_cost": cost_mean,
            "exact_cost": exact_cost,
            "cost_se": cost_se,
            "marek_db": marek_db_from_cost(cost_mean),
            "exact_marek_db": marek_db_from_cost(exact_cost),
            "marek_db_se_delta": marek_se,
            "pointwise_95_half_width_db": 1.959963984540054 * marek_se,
            "vacuum_cost": vacuum_bell_cost(),
        },
        "maximum_pointwise_95_half_width_db": max(all_half_widths),
        "exact_complex_gate": bool(gate_route and gate_common),
        "maximum_studentized_exact_residual": max(student_route, student_common),
        "maximum_studentized_exact_residual_semantics": (
            "diagnostic only; it can be dominated by analytically degenerate imaginary "
            "components whose gate threshold includes the additive absolute floor"
        ),
        "maximum_absolute_exact_residual": maximum_component["absolute_residual"],
        "maximum_absolute_exact_residual_component": maximum_component,
        "maximum_exact_gate_component_threshold": maximum_component[
            "component_threshold"
        ],
        "exact_complex_gate_policy": {
            "componentwise_threshold": "exact_gate_z * standard_error + absolute_tolerance",
            "exact_gate_z": float(exact_gate_z),
            "absolute_tolerance": float(exact_absolute_tolerance),
        },
        "runtime_seconds": {
            "total": float(sum(runtimes)),
            "mean_per_shot": float(np.mean(runtimes)),
            "p95_per_shot": float(np.quantile(runtimes, 0.95)),
        },
        "sampler_audit": {
            "maximum_imaginary_residue": max_sampler_imaginary,
            "minimum_audited_density": minimum_sampler_density,
            "failures": 0,
            "failure_policy": "fail-closed-abort-cell",
            "failures_semantics": (
                "zero because any sampler failure aborts the cell; this is not an "
                "independently measured failure counter"
            ),
        },
    }


def cell_id(
    *,
    family: FiniteEnergyFamily,
    route: BellRoute,
    resource_db: float,
    sensor_db: float,
    resource_ansatz: ResourceAnsatz | str = ResourceAnsatz.LEGACY_MTILDE,
) -> str:
    family_token = "fixed" if family is FiniteEnergyFamily.FIXED_LATTICE_GAUSSIAN_ENVELOPE else "fock"
    ansatz = ResourceAnsatz(resource_ansatz)
    prefix = "" if ansatz is ResourceAnsatz.LEGACY_MTILDE else "theorem1__"
    return f"{prefix}{family_token}__{route.value}__r{resource_db:06.3f}__s{sensor_db:06.3f}"


_BLOCK_NAME = re.compile(r"block_(\d{6})_(\d{6})\.json")


def _load_blocks(
    cell_dir: Path,
    *,
    expected_fingerprint: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    expected = 0
    for path in sorted(cell_dir.glob("block_*.json")):
        match = _BLOCK_NAME.fullmatch(path.name)
        if match is None:
            raise RuntimeError(f"malformed block filename {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA:
            raise RuntimeError(f"bad block schema in {path}")
        if payload.get("cell_fingerprint") != expected_fingerprint:
            raise RuntimeError(f"cell fingerprint mismatch in {path}")
        if int(payload["start_shot"]) != expected:
            raise RuntimeError(f"non-contiguous block sequence at {path}")
        block_records = payload["records"]
        stop = int(payload["stop_shot_exclusive"])
        if not block_records or stop != expected + len(block_records):
            raise RuntimeError(f"block length/header mismatch in {path}")
        filename_start, filename_last = map(int, match.groups())
        if filename_start != expected or filename_last != stop - 1:
            raise RuntimeError(f"block filename/header mismatch in {path}")
        for record in block_records:
            if int(record["shot_index"]) != expected:
                raise RuntimeError(f"shot index mismatch in {path}")
            records.append(record)
            expected += 1
    return records


def run_cell(task: Mapping[str, object]) -> dict[str, object]:
    """Run or resume one route/model/resource/sensor cell."""

    block_shots = int(task["block_shots"])
    min_shots = int(task["min_shots"])
    max_shots = int(task["max_shots"])
    if block_shots <= 0:
        raise ValueError("block_shots must be positive")
    if min_shots <= 0 or max_shots <= 0 or min_shots > max_shots:
        raise ValueError("shot bounds must satisfy 0 < min_shots <= max_shots")

    route = BellRoute(task["route"])
    family = FiniteEnergyFamily(task["family"])
    resource_ansatz = ResourceAnsatz(
        task.get("resource_ansatz", ResourceAnsatz.LEGACY_MTILDE.value)
    )
    output_root = Path(task["output_root"])
    identifier = cell_id(
        family=family,
        route=route,
        resource_db=float(task["resource_db"]),
        sensor_db=float(task["sensor_db"]),
        resource_ansatz=resource_ansatz,
    )
    cell_dir = output_root / "cells" / identifier
    cell_dir.mkdir(parents=True, exist_ok=True)
    task_with_ansatz = dict(task)
    task_with_ansatz["resource_ansatz"] = resource_ansatz.value
    config = {
        key: task_with_ansatz[key]
        for key in (
            "route",
            "family",
            "resource_ansatz",
            "resource_db",
            "sensor_db",
            "kmax",
            "feedforward",
            "sampler",
            "rejection_method",
            "master_seed",
            "block_shots",
            "min_shots",
            "max_shots",
            "target_95_half_width_db",
            "exact_gate_z",
            "exact_absolute_tolerance",
            "implementation_fingerprint",
        )
    }
    fingerprint = sha256_json(config)
    config_path = cell_dir / "CELL_CONFIG.json"
    if config_path.exists():
        prior = json.loads(config_path.read_text(encoding="utf-8"))
        if prior["fingerprint"] != fingerprint:
            raise RuntimeError(f"resume fingerprint mismatch in {cell_dir}")
    else:
        _atomic_json(config_path, {"schema": SCHEMA, "fingerprint": fingerprint, "config": config})

    engine = BellTrajectoryEngine(
        route=route,
        family=family,
        resource_ansatz=resource_ansatz,
        resource_db=float(task["resource_db"]),
        sensor_db=float(task["sensor_db"]),
        kmax=int(task["kmax"]),
        feedforward=FeedforwardMode(task["feedforward"]),
        sampler=str(task["sampler"]),
        rejection_method=str(task["rejection_method"]),
    )
    exact_route = engine.exact_born_characteristics()
    exact_common = engine.exact_born_characteristics(common_bell_betas())
    records = _load_blocks(cell_dir, expected_fingerprint=fingerprint)
    if len(records) > max_shots:
        raise RuntimeError(
            f"stored prefix has {len(records)} shots, beyond configured maximum {max_shots}"
        )
    summary = None
    if records:
        summary = summarize_records(
            records,
            route=route,
            exact_route=exact_route,
            exact_common=exact_common,
            exact_gate_z=float(task["exact_gate_z"]),
            exact_absolute_tolerance=float(task["exact_absolute_tolerance"]),
        )
    while len(records) < max_shots:
        if (
            summary is not None
            and len(records) >= min_shots
            and summary["maximum_pointwise_95_half_width_db"]
            <= float(task["target_95_half_width_db"])
        ):
            break
        start = len(records)
        stop = min(start + block_shots, max_shots)
        block_records = []
        for shot_index in range(start, stop):
            seed = semantic_seed(
                int(task["master_seed"]),
                route.value,
                float(task["resource_db"]),
                float(task["sensor_db"]),
                shot_index,
            )
            started = time.perf_counter()
            shot = engine.run(seed)
            block_records.append(
                shot_record(
                    shot,
                    shot_index=shot_index,
                    runtime_seconds=time.perf_counter() - started,
                )
            )
        block_path = cell_dir / f"block_{start:06d}_{stop - 1:06d}.json"
        _atomic_json(
            block_path,
            {
                "schema": SCHEMA,
                "cell_fingerprint": fingerprint,
                "start_shot": start,
                "stop_shot_exclusive": stop,
                "records": block_records,
            },
        )
        records.extend(block_records)
        summary = summarize_records(
            records,
            route=route,
            exact_route=exact_route,
            exact_common=exact_common,
            exact_gate_z=float(task["exact_gate_z"]),
            exact_absolute_tolerance=float(task["exact_absolute_tolerance"]),
        )
        precision_met = (
            len(records) >= min_shots
            and summary["maximum_pointwise_95_half_width_db"]
            <= float(task["target_95_half_width_db"])
        )
        if precision_met:
            break

    summary = summarize_records(
        records,
        route=route,
        exact_route=exact_route,
        exact_common=exact_common,
        exact_gate_z=float(task["exact_gate_z"]),
        exact_absolute_tolerance=float(task["exact_absolute_tolerance"]),
    )
    summary.update(
        {
            "schema": SCHEMA,
            "cell_id": identifier,
            "cell_fingerprint": fingerprint,
            "config": config,
            "precision_gate": (
                len(records) >= min_shots
                and summary["maximum_pointwise_95_half_width_db"]
                <= float(task["target_95_half_width_db"])
            ),
        }
    )
    summary["production_gate"] = bool(
        summary["precision_gate"]
        and summary["exact_complex_gate"]
        and summary["sampler_audit"]["failures"] == 0
    )
    _atomic_json(cell_dir / "SUMMARY.json", summary)
    return summary
