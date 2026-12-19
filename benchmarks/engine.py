"""Run resolved benchmark scenarios in isolated Python interpreters.

The controller sends each resolved scenario as JSON and collects a
structured execution summary. Model and workload providers run inside
the worker.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from benchmarks.config import Scenario, StatePolicy, Suite
from benchmarks.contracts import ComparisonStatus
from benchmarks.measurement import PhaseMeasurement

ScenarioStatus = Literal["completed", "partial", "failed"]


class _RunModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PhaseExecution(_RunModel):
    """Outcome of one subject and phase.

    The requested state policy is recorded alongside the independent
    functional check; timing follows the policy in a separate operation.
    """

    role: str
    phase: str
    worker_group: int = 0
    requested_state_policy: StatePolicy
    status: Literal["ok", "failed", "unsupported"]
    semantics: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ComparisonExecution(_RunModel):
    """Functional verdict, not a performance-comparability guarantee."""

    phase: str
    candidate: str
    worker_group: int = 0
    status: ComparisonStatus
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class DatasetExecution(_RunModel):
    """Observed dataset provenance in one independent worker."""

    worker_group: int
    metadata: dict[str, Any]
    splits: tuple[str, ...]
    targets: tuple[str, ...]


class ScenarioExecution(_RunModel):
    """Functional checks and raw timing observations across worker groups."""

    name: str
    status: ScenarioStatus
    worker_pid: int | None = None
    worker_pids: tuple[int, ...] = ()
    phases: tuple[PhaseExecution, ...] = ()
    comparisons: tuple[ComparisonExecution, ...] = ()
    measurements: tuple[PhaseMeasurement, ...] = ()
    datasets: tuple[DatasetExecution, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None


def _run_group(
    scenario: Scenario,
    worker_group: int,
    budget_seconds: float,
    checkpoint: Path | None = None,
) -> ScenarioExecution:
    """Execute one independent worker group with its remaining time budget.

    Parameters
    ----------
    scenario : Scenario
        Fully expanded configuration. Neither the controller nor the worker
        mutates its resolved parameters.
    worker_group : int
        Index of this independent group within the scenario.
    budget_seconds : float
        Remaining wall-clock budget for this group, including worker startup.

    Returns
    -------
    ScenarioExecution
        Functional verdicts and timing observations from this group. Raw
        model outputs stay in the worker: they need not be JSON-serializable.

    Notes
    -----
    A new Python interpreter is launched using ``sys.executable``. The worker
    imports providers independently and receives a JSON snapshot via stdin.
    ``PYTHONHASHSEED`` is fixed, but deterministic model behavior still
    depends on the providers and their explicit random seeds.
    """
    if scenario.measurement.isolation != "subprocess":
        raise ValueError("Only subprocess isolation is supported")

    # Detached JSON snapshot: even nested mutable parameters cannot be
    # changed in the parent's resolved Scenario by user-defined providers.
    snapshot = json.dumps(
        {
            "scenario": scenario.model_dump(mode="json"),
            "worker_group": worker_group,
            "budget_seconds": budget_seconds,
            "checkpoint": str(checkpoint.resolve()) if checkpoint is not None else None,
        }
    )
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = "0"

    def identified(result: ScenarioExecution) -> bool:
        return (
            result.name == scenario.name
            and result.worker_pid is not None
            and all(item.worker_group == worker_group for item in result.measurements)
            and all(item.worker_group == worker_group for item in result.phases)
            and all(item.worker_group == worker_group for item in result.comparisons)
            and all(item.worker_group == worker_group for item in result.datasets)
        )

    def failed(error: str) -> ScenarioExecution:
        # A killed worker may have persisted valid observations before it died.
        if checkpoint is not None and checkpoint.is_file():
            try:
                recovered = ScenarioExecution.model_validate_json(
                    checkpoint.read_text(encoding="utf-8")
                )
                if identified(recovered):
                    return recovered.model_copy(
                        update={
                            "status": "failed",
                            "error": error,
                            "measurements": tuple(
                                item.model_copy(update={"comparable": False})
                                for item in recovered.measurements
                            ),
                        }
                    )
            except (OSError, ValueError):
                error += "; worker checkpoint could not be read"
        return ScenarioExecution(name=scenario.name, status="failed", error=error)

    try:
        process = subprocess.run(
            [sys.executable, "-m", "benchmarks.scenario_worker"],
            input=snapshot,
            text=True,
            capture_output=True,
            check=False,
            timeout=budget_seconds,
            env=environment,
        )
    except subprocess.TimeoutExpired:
        return failed("Worker exceeded max_case_duration_seconds")
    except OSError as exc:
        return ScenarioExecution(
            name=scenario.name,
            status="failed",
            error=f"Cannot start worker: {type(exc).__name__}: {exc}",
        )

    if process.returncode != 0:
        return failed(
            process.stderr.strip()[-2000:]
            or f"Worker exited with code {process.returncode}"
        )

    try:
        result = ScenarioExecution.model_validate_json(process.stdout)
    except (ValidationError, ValueError) as exc:
        return failed(f"Invalid worker response: {exc}")
    if not identified(result):
        return failed("Worker response does not identify the requested scenario/group")
    return result


def run_scenario(
    scenario: Scenario, *, checkpoint_dir: Path | None = None
) -> ScenarioExecution:
    """Run independent worker groups and keep all successful raw observations.

    Each group uses a new interpreter and repeats the functional gate
    before timing.
    The case duration limits the entire sequence of worker groups, not each
    group individually. All per-group observations and verdicts are
    retained in the returned summary; persistent storage is a separate layer.
    """
    deadline = time.monotonic() + scenario.measurement.max_case_duration_seconds
    groups: list[ScenarioExecution] = []
    interrupted = False
    for index in range(scenario.measurement.worker_groups):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            interrupted = True
            break
        checkpoint = (
            checkpoint_dir / f"group-{index:04d}.json"
            if checkpoint_dir is not None
            else None
        )
        group = _run_group(scenario, index, remaining, checkpoint)
        groups.append(group)
        if group.status == "failed":
            break
        if scenario.compare is not None and (
            any(item.status != "pass" for item in group.comparisons)
            and scenario.compare.on_failure == "invalidate_comparison"
        ):
            break

    phases = tuple(item for group in groups for item in group.phases)
    comparisons = tuple(item for group in groups for item in group.comparisons)
    measurements = tuple(item for group in groups for item in group.measurements)
    worker_pids = tuple(
        group.worker_pid for group in groups if group.worker_pid is not None
    )
    errors = [
        f"group {index}: {group.error}"
        for index, group in enumerate(groups)
        if group.error
    ]
    if interrupted:
        errors.append("Case duration exhausted before all worker groups")
    if any(group.status == "failed" for group in groups) or not groups:
        status: ScenarioStatus = "failed"
    elif interrupted or len(groups) != scenario.measurement.worker_groups:
        status = "partial"
    elif any(group.status == "partial" for group in groups):
        status = "partial"
    else:
        status = "completed"
    return ScenarioExecution(
        name=scenario.name,
        status=status,
        worker_pid=worker_pids[0] if worker_pids else None,
        worker_pids=worker_pids,
        phases=phases,
        comparisons=comparisons,
        measurements=measurements,
        datasets=tuple(item for group in groups for item in group.datasets),
        warnings=tuple(item for group in groups for item in group.warnings),
        error="; ".join(errors) or None,
    )


def run_suite(suite: Suite) -> tuple[ScenarioExecution, ...]:
    """Run expanded scenarios in order, with isolated workers per group."""
    return tuple(run_scenario(scenario) for scenario in suite.scenarios)
