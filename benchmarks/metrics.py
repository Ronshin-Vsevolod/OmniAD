"""Interpret collected benchmark observations against the experiment plan.

Integration
-----------
config.Scenario describes the requested metrics, phases, state policies
and measurement budget. engine.run_scenario() returns a ScenarioExecution
containing the PhaseMeasurement, TrialRound and TimedObservation objects
created by measurement.measure_phase().

result_store.execute_run() passes the scenario and execution to
metric_availability(). The name-to-handler registry dispatches each
request and returns MetricAvailability records for persistent storage.

Timing validation
-----------------
assess_timing() owns the check of observed groups, rounds and roles against
the plan. Its TimingAssessment provides both overall and per-phase
statuses. The elapsed-time handler uses it when finalizing a run.
reporting.generate_report() assesses saved observations once at the file
boundary and shares the per-phase results with all timing summaries and
paired calculations. Availability of a timing series does not establish
functional equivalence; comparison eligibility is handled separately.

This is a reporting-side extension point, not a worker-side metric provider.
It does not execute workloads or collect additional measurements. Quality
and resource metrics will require their own collection strategies.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict

from benchmarks.config import MetricSpec, Scenario
from benchmarks.engine import ScenarioExecution
from benchmarks.measurement import PhaseMeasurement, TimedObservation

MetricStatus = Literal[
    "ok", "failed", "unsupported", "not_applicable", "inconclusive", "not_requested"
]


class MetricAvailability(BaseModel):
    """Availability of a requested metric, with no fabricated numeric value."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: MetricStatus
    reason: str | None = None


MetricHandler = Callable[[MetricSpec, Scenario, ScenarioExecution], MetricAvailability]


def seconds_per_call(observation: TimedObservation) -> float | None:
    """Return a usable duration, never a fabricated value for a failed trial."""
    elapsed = observation.elapsed_seconds
    if (
        observation.status != "ok"
        or elapsed is None
        or not math.isfinite(elapsed)
        or elapsed <= 0
        or observation.calls <= 0
    ):
        return None
    return elapsed / observation.calls


def complete_timing_group(scenario: Scenario, measurement: PhaseMeasurement) -> bool:
    """Validate the planned round/role structure before claiming completeness."""
    profile = scenario.measurement
    phase = scenario.workload.phases.get(measurement.phase)
    roles = set(scenario.subjects)
    if (
        not profile.timing
        or phase is None
        or not phase.measure
        or measurement.status != "ok"
        or measurement.state_policy != phase.state
        or not 0 <= measurement.worker_group < profile.worker_groups
        or len(measurement.rounds) != profile.trials_per_worker
        or {round_.trial for round_ in measurement.rounds}
        != set(range(profile.trials_per_worker))
    ):
        return False
    for round_ in measurement.rounds:
        if (
            round_.status != "ok"
            or len(round_.order) != len(roles)
            or set(round_.order) != roles
            or len(round_.observations) != len(roles)
        ):
            return False
        for position, (role, observation) in enumerate(
            zip(round_.order, round_.observations)
        ):
            if (
                observation.role != role
                or observation.order_index != position
                or observation.state_policy != phase.state
                or seconds_per_call(observation) is None
                or observation.elapsed_seconds is None
                or observation.elapsed_seconds < profile.min_batch_seconds
                or (phase.state != "reuse_fitted_readonly" and observation.calls != 1)
            ):
                return False
    return True


@dataclass(frozen=True)
class PhaseTiming:
    """Assessment of one phase across the planned worker groups."""

    status: MetricStatus
    measurements: tuple[PhaseMeasurement, ...]


@dataclass(frozen=True)
class TimingAssessment:
    """One assessment for all consumers of the same execution snapshot."""

    status: MetricStatus
    phases: Mapping[str, PhaseTiming]


def assess_timing(scenario: Scenario, result: ScenarioExecution) -> TimingAssessment:
    """Assess completeness once per execution snapshot or offline report.

    Group validation belongs here; consumers use the resulting phase statuses.
    Failed or incomplete measurements are kept for diagnostic reporting.
    """
    profile = scenario.measurement
    expected_groups = set(range(profile.worker_groups))
    phases: dict[str, PhaseTiming] = {}
    for name, phase in scenario.workload.phases.items():
        measurements = tuple(m for m in result.measurements if m.phase == name)
        status: MetricStatus
        if not profile.timing or not phase.measure:
            status = "not_requested"
        elif (
            result.status == "failed"
            or any(m.status == "failed" for m in measurements)
            or any(p.phase == name and p.status == "failed" for p in result.phases)
        ):
            status = "failed"
        elif any(p.phase == name and p.status == "unsupported" for p in result.phases):
            status = "unsupported"
        elif measurements and all(m.status == "unsupported" for m in measurements):
            status = "unsupported"
        elif (
            len(measurements) == profile.worker_groups
            and {m.worker_group for m in measurements} == expected_groups
            and all(complete_timing_group(scenario, m) for m in measurements)
        ):
            status = "ok"
        else:
            status = "inconclusive"
        phases[name] = PhaseTiming(status=status, measurements=measurements)

    requested = {
        name for name, item in phases.items() if item.status != "not_requested"
    }
    statuses = {phases[name].status for name in requested}
    overall: MetricStatus
    if not requested:
        overall = "not_requested"
    elif result.status == "failed" or "failed" in statuses:
        overall = "failed"
    elif any(m.phase not in requested for m in result.measurements):
        overall = "inconclusive"
    elif statuses == {"unsupported"}:
        overall = "unsupported"
    elif statuses == {"ok"}:
        overall = "ok"
    else:
        overall = "inconclusive"
    return TimingAssessment(status=overall, phases=MappingProxyType(phases))


def _elapsed_time(
    request: MetricSpec, scenario: Scenario, result: ScenarioExecution
) -> MetricAvailability:
    """Determine whether the requested timing series has been collected."""
    assessment = assess_timing(scenario, result)
    status = assessment.status
    if status != "not_requested" and (request.params or request.when is not None):
        return MetricAvailability(
            name=request.name,
            status="unsupported",
            reason="elapsed_time has no metric-specific parameters or conditions",
        )
    return MetricAvailability(
        name=request.name,
        status=status,
        reason=(
            None
            if status in ("ok", "not_requested")
            else "See phase and worker diagnostics"
        ),
    )


BUILTIN_HANDLERS: Mapping[str, MetricHandler] = MappingProxyType(
    {
        "elapsed_time": _elapsed_time,
    }
)


def requested_metrics(scenario: Scenario) -> tuple[MetricSpec, ...]:
    """Combine explicit requests with metrics implied by the measurement profile.

    The profile controls collection. The elapsed-time status is always recorded,
    including when timing is disabled. A separate memory run implies peak RSS.
    Explicit requests take precedence over these defaults.
    """
    requests: dict[str, MetricSpec] = {}
    for metric in scenario.metrics:
        request = MetricSpec(name=metric) if isinstance(metric, str) else metric
        if request.name in requests:
            raise ValueError(f"Duplicate metric request: {request.name!r}")
        requests[request.name] = request
    requests.setdefault("elapsed_time", MetricSpec(name="elapsed_time"))
    if scenario.measurement.memory == "separate_run":
        requests.setdefault("peak_rss", MetricSpec(name="peak_rss"))
    return tuple(requests.values())


def build_metric_registry(
    handlers: Mapping[str, MetricHandler] | None = None,
) -> dict[str, MetricHandler]:
    """Create an independent registry without replacing built-in handlers."""
    registry = dict(BUILTIN_HANDLERS)
    if handlers is not None:
        overlap = registry.keys() & handlers.keys()
        if overlap:
            raise ValueError(
                f"Cannot override built-in metric handlers: {sorted(overlap)}"
            )
        registry.update(handlers)
    return registry


def metric_availability(
    scenario: Scenario,
    result: ScenarioExecution,
    *,
    registry: Mapping[str, MetricHandler] = BUILTIN_HANDLERS,
) -> tuple[MetricAvailability, ...]:
    """Dispatch by name; unknown metrics remain visible as unsupported.

    Handlers consume the resolved request (including params and applicability
    hint) and saved execution data. The dispatcher does not interpret
    metric-specific parameters or assume their applicability.
    """
    metrics: list[MetricAvailability] = []
    for request in requested_metrics(scenario):
        handler = registry.get(request.name)
        if handler is None:
            metrics.append(
                MetricAvailability(
                    name=request.name,
                    status="unsupported",
                    reason="No metric implementation in the current engine",
                )
            )
            continue
        try:
            # Frozen Pydantic models still contain mutable nested metadata.
            # A handler must not be able to corrupt another metric or the raw record.
            availability = handler(
                request.model_copy(deep=True),
                scenario.model_copy(deep=True),
                result.model_copy(deep=True),
            )
            if not isinstance(availability, MetricAvailability):
                raise TypeError("Handler must return MetricAvailability")
            if availability.name != request.name:
                raise ValueError("Metric handler returned the wrong metric name")
        except Exception as exc:
            availability = MetricAvailability(
                name=request.name,
                status="failed",
                reason=f"{type(exc).__name__}: {exc}",
            )
        metrics.append(availability)
    return tuple(metrics)
