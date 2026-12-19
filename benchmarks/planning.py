"""Static execution planning for resolved benchmark suites."""

from __future__ import annotations

from dataclasses import dataclass

from benchmarks.config import Scenario, Suite


@dataclass(frozen=True)
class PlannedScenario:
    """Counts for a scenario, not measurements or capability guarantees."""

    name: str
    profile: str
    subjects: int
    measured_phases: int
    worker_groups: int
    timed_trials: int
    warmup_calls: int
    max_case_duration_seconds: float
    device: str | None = None


@dataclass(frozen=True)
class Plan:
    """Finite static expansion and measurement budget estimate."""

    suite: str
    scenarios: tuple[PlannedScenario, ...]
    total_timed_trials: int
    total_warmup_calls: int


def _plan_scenario(scenario: Scenario) -> PlannedScenario:
    """Estimate the number of timed observations and warmup calls.

    Each measured phase runs for every subject in every worker group.
    Within a group, the measurement profile defines the trial count.

    Warmups depend on the phase state policy and are excluded from
    timed observations.

    This estimate does not include dataset loading, model preparation,
    correctness checks or separate resource measurements.
    """
    profile = scenario.measurement
    measured = [
        phase
        for phase in scenario.workload.phases.values()
        if phase.measure and profile.timing
    ]
    subjects = len(scenario.subjects)
    timed_trials = (
        profile.worker_groups * profile.trials_per_worker * subjects * len(measured)
    )
    warmups = sum(
        profile.warmup_readonly
        if phase.state == "reuse_fitted_readonly"
        else profile.warmup_mutating
        for phase in measured
    )
    return PlannedScenario(
        name=scenario.name,
        profile=scenario.measurement_name,
        subjects=subjects,
        measured_phases=len(measured),
        worker_groups=profile.worker_groups,
        timed_trials=timed_trials,
        warmup_calls=warmups * profile.worker_groups * subjects,
        max_case_duration_seconds=profile.max_case_duration_seconds,
        device=scenario.device,
    )


def plan_suite(suite: Suite) -> Plan:
    """Preview a suite without importing providers or constructing models.

    Counts assume all requested measurements run to completion. They exclude
    correctness checks, setup, separate memory probes and retries, which
    will be specified by the execution and measurement engines.
    """
    cases = tuple(_plan_scenario(scenario) for scenario in suite.scenarios)
    return Plan(
        suite=suite.name,
        scenarios=cases,
        total_timed_trials=sum(case.timed_trials for case in cases),
        total_warmup_calls=sum(case.warmup_calls for case in cases),
    )


def format_plan(plan: Plan) -> str:
    """Render a concise text preview suitable for the CLI."""
    lines = [
        f"Suite: {plan.suite} ({len(plan.scenarios)} expanded scenarios)",
    ]
    for case in plan.scenarios:
        lines.append(
            f"- {case.name}: device={case.device or 'unspecified'}, "
            f"profile={case.profile}, subjects={case.subjects}, "
            f"phases={case.measured_phases}, workers={case.worker_groups}, "
            f"timed_trials={case.timed_trials}, warmups={case.warmup_calls}, "
            f"max_case_duration={case.max_case_duration_seconds:g}s"
        )
    lines.append(
        f"Total estimated timed trials: {plan.total_timed_trials}; "
        f"warmup calls: {plan.total_warmup_calls}"
    )
    lines.append(
        "Static plan only: provider availability, workload capabilities, "
        "state guarantees and devices are not yet checked."
    )
    return "\n".join(lines)
