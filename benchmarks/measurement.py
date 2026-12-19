"""Repeat and time complete workload operations in independent trial rounds.

The strategy owns scheduling, state lifetime, warmup and timing. Providers and
workloads retain ownership of model-specific setup and output transformations.
Each observation retains its role, order, worker and number of calls; no
statistical claims or derived speedup are made by this module.
"""

from __future__ import annotations

import gc
import hashlib
import random
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from copy import deepcopy
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from benchmarks.config import MeasurementProfile, StatePolicy
from benchmarks.contracts import (
    BenchmarkWorkload,
    DatasetBundle,
    PhaseCapabilities,
    SnapshotWorkload,
    SubjectProvider,
    SynchronizingWorkload,
    UnsupportedExecutionError,
)
from benchmarks.execution import execute_prepared, prepared_trial

ObservationStatus = Literal["ok", "failed", "inconclusive"]
MeasurementStatus = Literal["ok", "failed", "inconclusive", "unsupported"]
_MAX_BATCH_CALLS = 1024  # Bound the cost of very short repeated operations.


class _UnsupportedPhaseError(UnsupportedExecutionError):
    """A requested measurement mode has no declared workload support."""


class _MeasurementModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TimedObservation(_MeasurementModel):
    """One measured portion, including execute and user-facing output.

    ``elapsed_seconds`` is the total duration of ``calls`` user operations,
    not automatically a per-call latency. A failed portion has no duration.
    """

    role: str
    order_index: int
    state_policy: StatePolicy
    seed: int | None
    status: ObservationStatus
    elapsed_seconds: float | None = None
    calls: int = 0
    reason: str | None = None


class TrialRound(_MeasurementModel):
    """A paired round; order and missing/failed sides remain explicit."""

    trial: int
    order: tuple[str, ...]
    observations: tuple[TimedObservation, ...]
    status: Literal["ok", "partial", "failed"]


class PhaseMeasurement(_MeasurementModel):
    """Raw timings for a phase in one worker group.

    ``comparable`` is true only when functional equivalence was established
    and every requested timed portion completed with adequate resolution.
    Synchronization describes the selected barrier policy, not hardware placement.
    """

    phase: str
    worker_group: int
    worker_pid: int
    state_policy: StatePolicy
    ordering_seed: int
    status: MeasurementStatus
    comparable: bool
    work_included: Literal["execute+output"] = "execute+output"
    synchronization: Literal["none", "per_call"] = "none"
    rounds: tuple[TrialRound, ...] = ()
    reason: str | None = None


def _ordered_roles(
    roles: tuple[str, ...], count: int, seed: int
) -> tuple[tuple[str, ...], ...]:
    """Balance first position across rounds while randomizing the base order."""
    randomizer = random.Random(seed)
    orders: list[tuple[str, ...]] = []
    for offset in range(0, count, len(roles)):
        base = list(roles)
        randomizer.shuffle(base)
        for shift in range(min(len(roles), count - offset)):
            orders.append(tuple(base[shift:] + base[:shift]))
    return tuple(orders)


def _ordering_seed(name: str, phase: str, group: int, seed: int) -> int:
    """Derive stable order randomness independent of Python's hash seed."""
    key = f"{seed}|{name}|{phase}|{group}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def _capabilities(
    workload: BenchmarkWorkload,
    phase: str,
    params: Mapping[str, Any],
) -> PhaseCapabilities:
    """Validate declarations; an undeclared phase has no extra guarantees."""
    absent = object()
    describe = getattr(workload, "describe", absent)
    if describe is absent:
        return PhaseCapabilities()
    if not callable(describe):
        raise TypeError("workload.describe must be callable")
    descriptions = describe(params)
    if not isinstance(descriptions, Mapping):
        raise TypeError("workload.describe() must return a phase mapping")
    validated: dict[str, PhaseCapabilities] = {}
    for name, capabilities in descriptions.items():
        if not isinstance(name, str) or not name.strip():
            raise TypeError("workload.describe() phase names must be non-empty strings")
        if not isinstance(capabilities, PhaseCapabilities):
            raise TypeError(f"workload.describe()[{name!r}] must be PhaseCapabilities")
        validated[name] = capabilities
    # Use the already validated copy, not a custom Mapping.get implementation.
    return validated.get(phase, PhaseCapabilities())


def _verify_policy(
    workload: BenchmarkWorkload,
    phase: str,
    policy: StatePolicy,
    profile: MeasurementProfile,
    workload_params: Mapping[str, Any],
) -> PhaseCapabilities:
    """Reject unsupported policies and return the checked phase guarantees."""
    capabilities = _capabilities(workload, phase, workload_params)
    if policy == "restore_snapshot":
        if not capabilities.snapshot_restore:
            raise _UnsupportedPhaseError(
                f"Phase {phase!r} does not guarantee snapshot restoration"
            )
        if not all(
            callable(getattr(workload, method, None))
            for method in ("snapshot", "restore")
        ):
            raise _UnsupportedPhaseError(
                f"Phase {phase!r} requires snapshot() and restore() hooks"
            )
    if policy == "reuse_fitted_readonly" and not capabilities.readonly:
        raise _UnsupportedPhaseError(
            f"Phase {phase!r} has no read-only reuse guarantee"
        )
    if policy == "cumulative" and not capabilities.cumulative:
        raise _UnsupportedPhaseError(
            f"Phase {phase!r} has no cumulative-state guarantee"
        )
    if capabilities.sync_required and profile.gpu_sync == "none":
        raise _UnsupportedPhaseError(f"Phase {phase!r} requires synchronization")
    if capabilities.sync_required or profile.gpu_sync == "required":
        if not callable(getattr(workload, "synchronize", None)):
            raise _UnsupportedPhaseError(
                f"Phase {phase!r} requires a synchronization hook"
            )
    return capabilities


def _operation(
    workload: BenchmarkWorkload,
    phase: str,
    prepared: Any,
    profile: MeasurementProfile,
    capabilities: PhaseCapabilities,
    *,
    batch: bool,
    max_seconds: float,
) -> tuple[float, int]:
    """Time execute + output using prevalidated, fixed phase guarantees."""
    requires_sync = capabilities.sync_required or profile.gpu_sync == "required"
    sync_workload = cast(SynchronizingWorkload, workload)
    if requires_sync:
        sync_workload.synchronize(prepared)

    start = time.perf_counter_ns()
    calls = 0
    while True:
        execute_prepared(workload, phase, prepared)
        if requires_sync:
            sync_workload.synchronize(prepared)
        calls += 1
        elapsed = (time.perf_counter_ns() - start) / 1e9
        if (
            not batch
            or elapsed >= profile.min_batch_seconds
            or elapsed >= max_seconds
            or calls >= _MAX_BATCH_CALLS
        ):
            return elapsed, calls


def measure_phase(
    *,
    name: str,
    phase: str,
    state_policy: StatePolicy,
    profile: MeasurementProfile,
    data: DatasetBundle,
    providers: Mapping[str, SubjectProvider],
    subject_params: Mapping[str, Mapping[str, Any]],
    workload_factory: Callable[[], BenchmarkWorkload],
    workload_params: Mapping[str, Any],
    seeds: Mapping[str, int | None],
    worker_group: int,
    worker_pid: int,
    comparable: bool,
    deadline: float,
    checkpoint: Callable[[PhaseMeasurement], None] | None = None,
) -> PhaseMeasurement:
    """Perform warmups and paired timings without including setup or cleanup.

    Parameters
    ----------
    name : str
        Resolved scenario name, used to derive reproducible ordering.
    phase : str
        Workload operation to time.
    state_policy : StatePolicy
        Required initial-state behavior for successive trials.
    profile : MeasurementProfile
        Repetition count, warmup, ordering and timing budget.
    data : DatasetBundle
        Shared, non-mutated dataset supplied to each prepared trial.
    providers : Mapping[str, SubjectProvider]
        Independent subject factories keyed by role.
    subject_params : Mapping[str, Mapping[str, Any]]
        Configuration of each subject factory.
    workload_factory : Callable[[], BenchmarkWorkload]
        Creates a workload for an independent trial.
    workload_params : Mapping[str, Any]
        Configuration passed to workload preparation.
    seeds : Mapping[str, int or None]
        Explicit subject seed by role; the ordering seed is separate.
    worker_group : int
        Index of this isolated process within the scenario.
    worker_pid : int
        Identifier of the process producing the observations.
    comparable : bool
        Whether the independent functional comparison passed.
    deadline : float
        Absolute monotonic-clock deadline for this worker's work.
    checkpoint : callable, optional
        Persist a provisional phase summary after each observed portion, outside
        the timer. A checkpoint does not establish a final comparison verdict.

    Returns
    -------
    PhaseMeasurement
        Paired rounds and individual observations, including unsuccessful ones.

    Notes
    -----
    Fresh trials create independent subjects. Declared read-only, cumulative
    and snapshot-backed phases retain one prepared state per subject within
    the group. Snapshot-backed phases capture the initial state once and
    restore it before each timed operation. Snapshots must be independent of
    future mutations; restoration is explicitly excluded from the timer.
    Repeating calls inside a timed portion is permitted only for read-only
    phases. Incomplete portions are inconclusive, never fabricated as zero.
    Neither preparation nor cleanup is included in an observation's timer.
    """
    order_seed = _ordering_seed(name, phase, worker_group, profile.ordering_seed)
    rounds: list[TrialRound] = []
    pending_round: TrialRound | None = None
    synchronized = False

    def result(
        status: MeasurementStatus,
        reason: str | None = None,
        pending: TrialRound | None = None,
    ) -> PhaseMeasurement:
        return PhaseMeasurement(
            phase=phase,
            worker_group=worker_group,
            worker_pid=worker_pid,
            state_policy=state_policy,
            ordering_seed=order_seed,
            status=status,
            comparable=comparable and status == "ok",
            synchronization="per_call" if synchronized else "none",
            rounds=tuple(rounds) if pending is None else (*rounds, pending),
            reason=reason,
        )

    def save_progress(
        index: int, order: tuple[str, ...], observations: list[TimedObservation]
    ) -> None:
        nonlocal pending_round
        # Retain an in-memory snapshot before attempting the checkpoint so a
        # write error cannot discard observations from the current round.
        pending_round = TrialRound(
            trial=index,
            order=order,
            observations=tuple(observations),
            status="partial",
        )
        # The complete round is persisted immediately after the last role.
        if checkpoint is not None and len(observations) < len(order):
            checkpoint(
                result(
                    "inconclusive",
                    "Worker has not finished the phase",
                    pending_round,
                )
            )

    if not providers:
        return result("unsupported", "At least one subject is required")
    try:
        probe_workload = workload_factory()
        declared = _verify_policy(
            probe_workload, phase, state_policy, profile, workload_params
        )
        synchronized = declared.sync_required or profile.gpu_sync == "required"
    except UnsupportedExecutionError as exc:
        return result("unsupported", str(exc))
    except Exception as exc:
        return result("failed", f"{type(exc).__name__}: {exc}")

    def make_prepared(
        role: str,
        stack: ExitStack,
    ) -> tuple[BenchmarkWorkload, Any, PhaseCapabilities]:
        workload = workload_factory()
        prepared = stack.enter_context(
            prepared_trial(
                providers[role],
                workload,
                data,
                phase=phase,
                subject_params=deepcopy(subject_params[role]),
                workload_params=deepcopy(workload_params),
                seed=seeds[role],
            )
        )
        return workload, prepared, declared

    roles = tuple(providers)
    warmups = (
        profile.warmup_readonly
        if state_policy == "reuse_fitted_readonly"
        else profile.warmup_mutating
    )

    try:
        with ExitStack() as lifetime:
            retained: dict[str, tuple[BenchmarkWorkload, Any, PhaseCapabilities]] = {}
            snapshots: dict[str, Any] = {}
            if state_policy != "fresh_trial":
                for role in roles:
                    workload, prepared, capabilities = make_prepared(role, lifetime)
                    retained[role] = workload, prepared, capabilities
                    if state_policy == "restore_snapshot":
                        snapshots[role] = cast(SnapshotWorkload, workload).snapshot(
                            prepared
                        )

            for role in roles:
                for _ in range(warmups):
                    if time.monotonic() >= deadline:
                        return result(
                            "inconclusive", "Time budget exhausted during warmup"
                        )
                    if state_policy == "reuse_fitted_readonly":
                        workload, prepared, capabilities = retained[role]
                        _operation(
                            workload,
                            phase,
                            prepared,
                            profile,
                            capabilities,
                            batch=False,
                            max_seconds=deadline - time.monotonic(),
                        )
                    else:
                        # Warmup must not advance the state of a timed trial.
                        with ExitStack() as warmup_stack:
                            workload, prepared, capabilities = make_prepared(
                                role, warmup_stack
                            )
                            _operation(
                                workload,
                                phase,
                                prepared,
                                profile,
                                capabilities,
                                batch=False,
                                max_seconds=deadline - time.monotonic(),
                            )

            for index, order in enumerate(
                _ordered_roles(roles, profile.trials_per_worker, order_seed)
            ):
                if time.monotonic() >= deadline:
                    return result(
                        "inconclusive", "Time budget exhausted before all trials"
                    )
                observations: list[TimedObservation] = []

                for position, role in enumerate(order):
                    if time.monotonic() >= deadline:
                        observations.append(
                            TimedObservation(
                                role=role,
                                order_index=position,
                                state_policy=state_policy,
                                seed=seeds[role],
                                status="inconclusive",
                                reason="Time budget exhausted",
                            )
                        )
                        save_progress(index, order, observations)
                        continue
                    try:
                        with ExitStack() as trial_stack:
                            if state_policy == "fresh_trial":
                                workload, prepared, capabilities = make_prepared(
                                    role, trial_stack
                                )
                            else:
                                workload, prepared, capabilities = retained[role]
                                if state_policy == "restore_snapshot":
                                    cast(SnapshotWorkload, workload).restore(
                                        prepared, snapshots[role]
                                    )
                            elapsed, calls = _operation(
                                workload,
                                phase,
                                prepared,
                                profile,
                                capabilities,
                                batch=state_policy == "reuse_fitted_readonly",
                                max_seconds=deadline - time.monotonic(),
                            )
                        status: ObservationStatus = (
                            "ok"
                            if elapsed >= profile.min_batch_seconds
                            else "inconclusive"
                        )
                        observations.append(
                            TimedObservation(
                                role=role,
                                order_index=position,
                                state_policy=state_policy,
                                seed=seeds[role],
                                status=status,
                                elapsed_seconds=elapsed,
                                calls=calls,
                                reason=(
                                    None
                                    if status == "ok"
                                    else "Portion shorter than min_batch_seconds"
                                ),
                            )
                        )
                    except Exception as exc:
                        observations.append(
                            TimedObservation(
                                role=role,
                                order_index=position,
                                state_policy=state_policy,
                                seed=seeds[role],
                                status="failed",
                                reason=f"{type(exc).__name__}: {exc}",
                            )
                        )

                    save_progress(index, order, observations)

                statuses = {item.status for item in observations}
                round_status: Literal["ok", "partial", "failed"]
                if statuses == {"ok"}:
                    round_status = "ok"
                elif statuses == {"failed"}:
                    round_status = "failed"
                else:
                    round_status = "partial"
                rounds.append(
                    TrialRound(
                        trial=index,
                        order=order,
                        observations=tuple(observations),
                        status=round_status,
                    )
                )
                pending_round = None
                if checkpoint is not None:
                    checkpoint(
                        result("inconclusive", "Worker has not finished the phase")
                    )
                # Cleanup only after both sides: a paired round shares
                # the same GC policy and is never interrupted by it.
                if profile.cleanup == "between_trials":
                    gc.collect()
    except Exception as exc:
        return result("failed", f"{type(exc).__name__}: {exc}", pending_round)

    if any(obs.status == "failed" for r in rounds for obs in r.observations):
        return result("failed", "One or more timed operations failed")
    if any(r.status != "ok" for r in rounds):
        return result("inconclusive", "One or more portions were underresolved")
    return result("ok")
