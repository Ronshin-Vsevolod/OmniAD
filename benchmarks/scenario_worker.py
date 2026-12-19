"""Execute a resolved benchmark scenario inside a worker process.

The worker reads a scenario from stdin, imports its trusted providers, loads
the dataset, checks independent user-facing results, then measures eligible
phases under their declared state policies. The worker writes functional
verdicts and raw timing observations to stdout as JSON. Arbitrary result
payloads stay inside the worker process.
The process boundary isolates execution state; it does not sandbox trusted code.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import Any, cast

from benchmarks.comparison import compare_results
from benchmarks.config import Scenario
from benchmarks.contracts import (
    BenchmarkWorkload,
    ComparisonContext,
    ComparisonVerdict,
    DatasetBundle,
    DatasetProvider,
    ResultArtifact,
    ResultComparator,
    SubjectProvider,
    UnsupportedExecutionError,
)
from benchmarks.engine import (
    ComparisonExecution,
    DatasetExecution,
    PhaseExecution,
    ScenarioExecution,
    ScenarioStatus,
)
from benchmarks.execution import run_trial
from benchmarks.measurement import PhaseMeasurement, measure_phase
from benchmarks.provider_loading import resolve_symbol
from benchmarks.result_io import atomic_json, diagnostic_metadata


class _DatasetFunction:
    """Adapt a dataset-loading function to ``DatasetProvider``."""

    def __init__(self, function: Callable[..., DatasetBundle]) -> None:
        self.function = function

    def load(self, params: Mapping[str, Any]) -> DatasetBundle:
        return self.function(params)


class _SubjectFunction:
    """Adapt a subject factory function to ``SubjectProvider``."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function

    def create(self, params: Mapping[str, Any], *, seed: int | None) -> Any:
        return self.function(params, seed=seed)


class _ComparatorFunction:
    """Adapt a comparison function to ``ResultComparator``."""

    def __init__(self, function: Callable[..., ComparisonVerdict]) -> None:
        self.function = function

    def compare(
        self,
        reference: ResultArtifact,
        candidate: ResultArtifact,
        context: ComparisonContext,
    ) -> ComparisonVerdict:
        return self.function(reference, candidate, context)


def _dataset_provider(path: str) -> DatasetProvider:
    """Resolve a dataset provider from a class, instance or function."""
    provider = resolve_symbol(path)
    if isinstance(provider, type):
        provider = provider()
    if callable(getattr(provider, "load", None)):
        return cast(DatasetProvider, provider)
    if callable(provider):
        return _DatasetFunction(provider)
    raise TypeError(f"Dataset provider {path!r} must implement load(params)")


def _subject_provider(path: str) -> SubjectProvider:
    """Resolve a factory for independently created subjects."""
    provider = resolve_symbol(path)
    if isinstance(provider, type):
        provider = provider()
    if callable(getattr(provider, "create", None)):
        return cast(SubjectProvider, provider)
    if callable(provider):
        return _SubjectFunction(provider)
    raise TypeError(f"Subject provider {path!r} must implement create(params, seed=)")


def _workload(path: str) -> BenchmarkWorkload:
    """Resolve a workload instance or call a zero-argument factory."""
    workload = resolve_symbol(path)
    if isinstance(workload, type):
        workload = workload()
    methods = ("prepare", "execute", "output", "cleanup")
    if not all(callable(getattr(workload, name, None)) for name in methods):
        if not callable(workload):
            raise TypeError(f"Workload {path!r} must implement {methods!r}")
        workload = workload()
    if not all(callable(getattr(workload, name, None)) for name in methods):
        raise TypeError(f"Workload {path!r} must implement {methods!r}")
    return cast(BenchmarkWorkload, workload)


def _comparator(path: str) -> ResultComparator:
    """Resolve a result comparator from a class, instance or function."""
    comparator = resolve_symbol(path)
    if isinstance(comparator, type):
        comparator = comparator()
    if callable(getattr(comparator, "compare", None)):
        return cast(ResultComparator, comparator)
    if callable(comparator):
        return _ComparatorFunction(comparator)
    raise TypeError(f"Comparator {path!r} must implement compare(...)")


def _seed(params: Mapping[str, Any]) -> int | None:
    """Pass through an explicitly declared subject seed, without guessing it."""
    seed = params.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("Subject params.seed must be an integer or null")
    return seed


def execute_scenario(
    scenario: Scenario,
    *,
    worker_group: int = 0,
    budget_seconds: float | None = None,
    checkpoint: Path | None = None,
) -> ScenarioExecution:
    """Check functional equivalence, then measure approved phases in one worker.

    Parameters
    ----------
    scenario : Scenario
        Expanded configuration containing provider paths, phases and comparison
        policy.
    worker_group : int, optional
        Index of this independent worker group.
    budget_seconds : float or None, optional
        Remaining execution budget, including functional checks and timing.

    Returns
    -------
    ScenarioExecution
        Per-trial outcomes and optional comparison verdicts. Model results
        remain in this process and need not be JSON-serializable.

    Notes
    -----
    The dataset is loaded once and must not be modified by workloads. The
    functional gate always uses fresh independent subjects. Timing observations
    use the declared state policy and are separate from this correctness run.
    """
    deadline = time.monotonic() + (
        scenario.measurement.max_case_duration_seconds
        if budget_seconds is None
        else budget_seconds
    )
    dataset = _dataset_provider(scenario.dataset.provider).load(
        deepcopy(scenario.dataset.params)
    )
    if not isinstance(dataset, DatasetBundle):
        raise TypeError("DatasetProvider.load() must return DatasetBundle")

    phases: list[PhaseExecution] = []
    comparisons: list[ComparisonExecution] = []
    measurements: list[PhaseMeasurement] = []
    has_error = False
    warnings: list[str] = []
    metadata = diagnostic_metadata(
        {
            field.name: getattr(dataset.metadata, field.name)
            for field in fields(dataset.metadata)
            if field.name != "properties"
        },
        warnings,
        "dataset",
    )
    metadata["properties"] = diagnostic_metadata(
        dataset.metadata.properties, warnings, "dataset.properties"
    )
    provenance = DatasetExecution(
        worker_group=worker_group,
        metadata=metadata,
        splits=tuple(dataset.splits),
        targets=tuple(dataset.targets),
    )

    def snapshot(
        status: ScenarioStatus, pending: PhaseMeasurement | None = None
    ) -> ScenarioExecution:
        return ScenarioExecution(
            name=scenario.name,
            status=status,
            worker_pid=os.getpid(),
            phases=tuple(phases),
            comparisons=tuple(comparisons),
            measurements=(
                tuple(measurements) if pending is None else (*measurements, pending)
            ),
            datasets=(provenance,),
            warnings=tuple(warnings),
        )

    def save_progress(pending: PhaseMeasurement | None = None) -> None:
        if checkpoint is not None:
            atomic_json(
                checkpoint,
                snapshot("partial", pending).model_dump(mode="json"),
                sync=False,
            )

    save_progress()
    for phase, phase_spec in scenario.workload.phases.items():
        outputs: dict[str, ResultArtifact] = {}
        for role, subject_spec in scenario.subjects.items():
            try:
                # run_trial creates a fresh subject and prepared state.
                # Each trial receives its own copy of the configuration.
                result = run_trial(
                    _subject_provider(subject_spec.provider),
                    _workload(scenario.workload.provider),
                    dataset,
                    phase=phase,
                    subject_params=deepcopy(scenario.execution_params(subject_spec)),
                    workload_params=deepcopy(
                        scenario.execution_params(scenario.workload)
                    ),
                    seed=_seed(subject_spec.params),
                )
            except UnsupportedExecutionError as exc:
                phases.append(
                    PhaseExecution(
                        role=role,
                        phase=phase,
                        worker_group=worker_group,
                        requested_state_policy=phase_spec.state,
                        status="unsupported",
                        error=str(exc),
                    )
                )
            except Exception as exc:
                has_error = True
                phases.append(
                    PhaseExecution(
                        role=role,
                        phase=phase,
                        worker_group=worker_group,
                        requested_state_policy=phase_spec.state,
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                outputs[role] = result
                phases.append(
                    PhaseExecution(
                        role=role,
                        phase=phase,
                        worker_group=worker_group,
                        requested_state_policy=phase_spec.state,
                        status="ok",
                        semantics=result.semantics,
                        metadata=diagnostic_metadata(
                            result.metadata,
                            warnings,
                            f"functional result {phase}/{role}",
                        ),
                    )
                )
            save_progress()

        if scenario.compare is not None:
            for role in scenario.subjects:
                if role == "reference":
                    continue
                if "reference" not in outputs or role not in outputs:
                    verdict = ComparisonVerdict(
                        "inconclusive", "One or both subject trials failed"
                    )
                else:
                    try:
                        verdict = compare_results(
                            outputs["reference"],
                            outputs[role],
                            _comparator(scenario.compare.provider),
                            context=ComparisonContext(
                                phase=phase,
                                parameters=deepcopy(scenario.compare.params),
                            ),
                        )
                    except Exception as exc:
                        has_error = True
                        verdict = ComparisonVerdict(
                            "inconclusive",
                            f"Comparator error: {type(exc).__name__}: {exc}",
                        )
                comparisons.append(
                    ComparisonExecution(
                        phase=phase,
                        candidate=role,
                        worker_group=worker_group,
                        status=verdict.status,
                        reason=verdict.reason,
                        details=diagnostic_metadata(
                            verdict.details, warnings, f"comparison {phase}/{role}"
                        ),
                    )
                )
                save_progress()

    for phase, phase_spec in scenario.workload.phases.items():
        if not scenario.measurement.timing or not phase_spec.measure:
            continue
        phase_checks = [item for item in comparisons if item.phase == phase]
        passed = bool(phase_checks) and all(
            check.status == "pass" for check in phase_checks
        )
        if scenario.compare is not None and not passed:
            if scenario.compare.on_failure != "allow_failed_comparison_for_diagnostics":
                continue
        if any(item.status != "ok" for item in phases if item.phase == phase):
            continue
        measurement = measure_phase(
            name=scenario.name,
            phase=phase,
            state_policy=phase_spec.state,
            profile=scenario.measurement,
            data=dataset,
            providers={
                role: _subject_provider(spec.provider)
                for role, spec in scenario.subjects.items()
            },
            subject_params={
                role: scenario.execution_params(spec)
                for role, spec in scenario.subjects.items()
            },
            workload_factory=lambda: _workload(scenario.workload.provider),
            workload_params=scenario.execution_params(scenario.workload),
            seeds={
                role: _seed(spec.params) for role, spec in scenario.subjects.items()
            },
            worker_group=worker_group,
            worker_pid=os.getpid(),
            comparable=passed,
            deadline=deadline,
            checkpoint=save_progress if checkpoint is not None else None,
        )
        measurements.append(measurement)
        save_progress()

    status: ScenarioStatus
    if has_error or any(item.status == "failed" for item in measurements):
        status = "failed"
    elif (
        any(item.status != "pass" for item in comparisons)
        or any(item.status != "ok" for item in measurements)
        or any(item.status != "ok" for item in phases)
    ):
        status = "partial"
    else:
        status = "completed"
    execution = snapshot(status)
    if checkpoint is not None:
        atomic_json(checkpoint, execution.model_dump(mode="json"), sync=False)
    return execution


def main() -> int:
    """Handle the JSON protocol between the controller and worker.

    Python-level prints from providers are redirected to stderr to keep the
    JSON channel separate. Failures use stderr and a nonzero exit code.
    """
    try:
        request = json.loads(sys.stdin.read())
        if "scenario" in request:
            scenario = Scenario.model_validate(request["scenario"])
            worker_group = request["worker_group"]
            budget_seconds = request["budget_seconds"]
            checkpoint = request.get("checkpoint")
        else:
            scenario = Scenario.model_validate(request)
            worker_group = 0
            budget_seconds = None
            checkpoint = None
        # Third-party providers may print arbitrary messages. Stdout is
        # reserved for the controller's JSON protocol.
        with redirect_stdout(sys.stderr):
            execution = execute_scenario(
                scenario,
                worker_group=worker_group,
                budget_seconds=budget_seconds,
                checkpoint=Path(checkpoint) if checkpoint is not None else None,
            )
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1
    sys.stdout.write(execution.model_dump_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
