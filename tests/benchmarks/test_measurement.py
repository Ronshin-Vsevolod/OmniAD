"""Contract tests for timing, ordering and benchmark trial state."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, cast

import pytest

from benchmarks.config import MeasurementProfile, StatePolicy
from benchmarks.contracts import (
    DatasetBundle,
    DatasetMetadata,
    PhaseCapabilities,
    ResultArtifact,
)
from benchmarks.measurement import PhaseMeasurement, _ordered_roles, measure_phase


class Factory:
    """Record the subjects created by the measurement strategy."""

    def __init__(self) -> None:
        self.created: list[dict[str, int]] = []

    def create(self, params: Mapping[str, Any], *, seed: int | None) -> Any:
        subject = {"calls": 0, "seed": seed or 0}
        self.created.append(subject)
        return subject


class Workload:
    """Provide separate read-only and mutating phases over simple objects."""

    def __init__(self) -> None:
        self.cleaned: list[dict[str, int]] = []
        self.outputs: list[int] = []

    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        return {
            "predict": PhaseCapabilities(readonly=True),
            "stream": PhaseCapabilities(cumulative=True),
        }

    def prepare(
        self,
        subject: Any,
        data: DatasetBundle,
        phase: str,
        params: Mapping[str, Any],
    ) -> Any:
        return subject

    def execute(self, phase: str, prepared: Any) -> int:
        if phase != "predict":
            prepared["calls"] += 1
        return prepared["calls"]

    def output(self, outcome: int) -> ResultArtifact:
        self.outputs.append(outcome)
        return ResultArtifact(outcome, "counter")

    def cleanup(self, prepared: Any) -> None:
        self.cleaned.append(prepared)


class SnapshotWorkload(Workload):
    """Provide an explicit, repeatable reset of a mutable prepared state."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[int] = []
        self.restores: list[int] = []

    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        return {"stream": PhaseCapabilities(snapshot_restore=True)}

    def snapshot(self, prepared: dict[str, int]) -> int:
        value = prepared["calls"]
        self.snapshots.append(value)
        return value

    def restore(self, prepared: dict[str, int], snapshot: int) -> None:
        self.restores.append(prepared["calls"])
        prepared["calls"] = snapshot


class SlowOutput(Workload):
    """Model cheap execution with observable output postprocessing."""

    def output(self, outcome: int) -> ResultArtifact:
        time.sleep(0.004)
        return super().output(outcome)


class SyncRequired(Workload):
    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        return {"predict": PhaseCapabilities(readonly=True, sync_required=True)}


def _data() -> DatasetBundle:
    return DatasetBundle(
        splits={"train": (1,)},
        metadata=DatasetMetadata(
            dataset_id="counter",
            source="test",
            version="1",
            split_protocol="fixed",
            data_semantics="single integer",
            label_protocol="none",
            train_usage="no labels",
        ),
    )


def _measure(
    factory: Factory,
    workload: Workload,
    *,
    phase: str = "fit",
    state: StatePolicy = "fresh_trial",
    profile: MeasurementProfile | None = None,
    roles: tuple[str, ...] = ("reference", "candidate"),
    deadline: float | None = None,
    checkpoint: Callable[[PhaseMeasurement], None] | None = None,
    workload_params: Mapping[str, Any] | None = None,
):
    return measure_phase(
        name="toy-case",
        phase=phase,
        state_policy=state,
        profile=profile
        or MeasurementProfile(
            worker_groups=1,
            trials_per_worker=3,
            warmup_readonly=1,
            warmup_mutating=0,
            min_batch_seconds=1e-9,
        ),
        data=_data(),
        providers={role: factory for role in roles},
        subject_params={role: {} for role in roles},
        workload_factory=lambda: workload,
        workload_params=workload_params or {},
        seeds={role: 17 for role in roles},
        worker_group=0,
        worker_pid=1234,
        comparable=True,
        deadline=time.monotonic() + 10 if deadline is None else deadline,
        checkpoint=checkpoint,
    )


def test_checkpoint_failure_retains_in_memory_partial_round() -> None:
    def broken_checkpoint(progress: PhaseMeasurement) -> None:
        raise OSError("checkpoint unavailable")

    result = _measure(Factory(), Workload(), checkpoint=broken_checkpoint)
    assert result.status == "failed"
    assert not result.comparable
    assert "checkpoint unavailable" in (result.reason or "")
    assert len(result.rounds) == 1
    assert result.rounds[0].status == "partial"
    assert len(result.rounds[0].observations) == 1
    assert result.rounds[0].observations[0].elapsed_seconds is not None


def test_balanced_order_is_reproducible_and_not_fixed_to_one_side() -> None:
    orders = _ordered_roles(("reference", "candidate"), 6, 23)
    assert orders == _ordered_roles(("reference", "candidate"), 6, 23)
    assert {order[0] for order in orders} == {"reference", "candidate"}
    assert sum(order[0] == "reference" for order in orders) == 3


def test_fresh_trials_create_and_clean_independent_models() -> None:
    factory = Factory()
    workload = Workload()

    result = _measure(factory, workload)
    assert result.status == "ok"
    assert len(result.rounds) == 3
    assert len(factory.created) == len(workload.cleaned) == 6
    assert all(model["calls"] == 1 for model in factory.created)
    assert all(
        observation.calls == 1 and observation.elapsed_seconds is not None
        for round_ in result.rounds
        for observation in round_.observations
    )
    assert all(round_.status == "ok" for round_ in result.rounds)


def test_readonly_reuses_one_prepared_subject_and_allows_batching() -> None:
    factory = Factory()
    workload = SlowOutput()
    profile = MeasurementProfile(
        worker_groups=1,
        trials_per_worker=2,
        warmup_readonly=1,
        min_batch_seconds=0.008,
    )
    result = _measure(
        factory,
        workload,
        phase="predict",
        state="reuse_fitted_readonly",
        profile=profile,
        roles=("candidate",),
    )

    assert result.status == "ok"
    assert len(factory.created) == len(workload.cleaned) == 1
    assert len(workload.outputs) >= 3  # one warmup and repeated timed portions
    assert all(r.observations[0].calls >= 2 for r in result.rounds)


def test_mutating_trials_are_not_repeated_to_fill_time_budget() -> None:
    factory = Factory()
    workload = Workload()
    profile = MeasurementProfile(
        worker_groups=1,
        trials_per_worker=2,
        min_batch_seconds=1.0,
        warmup_mutating=0,
    )
    result = _measure(factory, workload, profile=profile, roles=("candidate",))

    assert result.status == "inconclusive"
    assert len(factory.created) == 2
    assert [r.observations[0].calls for r in result.rounds] == [1, 1]
    assert all(r.observations[0].status == "inconclusive" for r in result.rounds)
    assert all(r.observations[0].elapsed_seconds is not None for r in result.rounds)
    assert result.comparable is False


def test_gc_cleanup_occurs_between_paired_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = Factory()
    collected_after: list[int] = []
    monkeypatch.setattr(
        "benchmarks.measurement.gc.collect",
        lambda: collected_after.append(len(factory.created)),
    )
    result = _measure(
        factory,
        Workload(),
        profile=MeasurementProfile(
            worker_groups=1,
            trials_per_worker=2,
            warmup_mutating=0,
            min_batch_seconds=1e-9,
            cleanup="between_trials",
        ),
    )
    assert result.status == "ok"
    assert collected_after == [2, 4]


def test_snapshot_restores_initial_state_for_every_timed_trial() -> None:
    factory = Factory()
    workload = SnapshotWorkload()
    result = _measure(
        factory,
        workload,
        phase="stream",
        state="restore_snapshot",
        profile=MeasurementProfile(
            worker_groups=1,
            trials_per_worker=3,
            warmup_mutating=1,
            min_batch_seconds=1e-9,
        ),
    )

    assert result.status == "ok"
    assert result.comparable is True
    # Two retained subjects and two separate warmup subjects.
    assert len(factory.created) == len(workload.cleaned) == 4
    assert workload.snapshots == [0, 0]
    assert workload.restores == [0, 0, 1, 1, 1, 1]
    assert workload.outputs == [1] * 8
    assert all(
        observation.calls == 1
        for round_ in result.rounds
        for observation in round_.observations
    )


def test_snapshot_declaration_without_hooks_is_unsupported() -> None:
    class MissingSnapshotHooks(Workload):
        def describe(
            self,
            params: Mapping[str, Any],
        ) -> Mapping[str, PhaseCapabilities]:
            return {"stream": PhaseCapabilities(snapshot_restore=True)}

    result = _measure(
        Factory(),
        MissingSnapshotHooks(),
        phase="stream",
        state="restore_snapshot",
    )
    assert result.status == "unsupported"
    assert result.rounds == ()
    assert "snapshot()" in (result.reason or "")


def test_snapshot_capture_failure_is_a_failed_measurement() -> None:
    class FailedSnapshot(SnapshotWorkload):
        def snapshot(self, prepared: dict[str, int]) -> int:
            raise RuntimeError("cannot capture state")

    factory = Factory()
    workload = FailedSnapshot()
    result = _measure(
        factory,
        workload,
        phase="stream",
        state="restore_snapshot",
    )
    assert result.status == "failed"
    assert "cannot capture state" in (result.reason or "")
    assert result.rounds == ()
    assert len(factory.created) == len(workload.cleaned) == 1


def test_cumulative_state_retains_its_intended_history() -> None:
    factory = Factory()
    workload = Workload()
    result = _measure(
        factory,
        workload,
        phase="stream",
        state="cumulative",
        roles=("candidate",),
    )
    assert result.status == "ok"
    assert len(factory.created) == 1
    assert workload.outputs == [1, 2, 3]
    assert len(workload.cleaned) == 1


@pytest.mark.parametrize(
    ("phase", "state"),
    [
        ("fit", "reuse_fitted_readonly"),
        ("fit", "cumulative"),
        ("fit", "restore_snapshot"),
    ],
)
def test_unverified_state_policy_is_rejected_without_timing(
    phase: str,
    state: StatePolicy,
) -> None:
    factory = Factory()
    result = _measure(factory, Workload(), phase=phase, state=state)
    assert result.status == "unsupported"
    assert result.rounds == ()
    assert factory.created == []
    assert result.reason


def test_broken_capability_declaration_is_failed_not_unsupported() -> None:
    class BrokenDescription(Workload):
        def describe(
            self,
            params: Mapping[str, Any],
        ) -> Mapping[str, PhaseCapabilities]:
            return {"predict": "readonly"}  # type: ignore[dict-item]

    result = _measure(
        Factory(),
        BrokenDescription(),
        phase="predict",
        state="reuse_fitted_readonly",
    )
    assert result.status == "failed"
    assert result.rounds == ()
    assert "PhaseCapabilities" in (result.reason or "")


def test_gpu_synchronization_requires_a_workload_hook() -> None:
    result = _measure(
        Factory(),
        SyncRequired(),
        phase="predict",
        state="reuse_fitted_readonly",
    )
    assert result.status == "unsupported"
    assert "synchronization" in (result.reason or "")


def test_required_sync_cannot_be_disabled() -> None:
    class Barrier(SyncRequired):
        def synchronize(self, prepared: Any) -> None:
            pass

    factory = Factory()
    result = _measure(
        factory,
        Barrier(),
        phase="predict",
        profile=MeasurementProfile(gpu_sync="none"),
    )
    assert result.status == "unsupported"
    assert not factory.created
    assert not result.rounds


def test_device_name_does_not_determine_synchronization() -> None:
    result = _measure(
        Factory(),
        Workload(),
        workload_params={"device": "synchronous-accelerator"},
    )
    assert result.status == "ok"
    assert result.synchronization == "none"


def test_sync_declaration_uses_resolved_workload_parameters() -> None:
    events: list[str] = []

    class ConfiguredSync(Workload):
        def describe(
            self,
            params: Mapping[str, Any],
        ) -> Mapping[str, PhaseCapabilities]:
            return {"fit": PhaseCapabilities(sync_required=params["async"])}

        def synchronize(self, prepared: Any) -> None:
            events.append("sync")

    result = _measure(
        Factory(),
        ConfiguredSync(),
        roles=("candidate",),
        workload_params={"async": True},
    )
    assert result.status == "ok"
    assert result.synchronization == "per_call"
    assert len(events) == 2 * len(result.rounds)

    events.clear()
    result = _measure(
        Factory(),
        ConfiguredSync(),
        roles=("candidate",),
        workload_params={"async": False},
    )
    assert result.status == "ok"
    assert result.synchronization == "none"
    assert not events


def test_output_cost_is_included_in_the_measured_operation() -> None:
    profile = MeasurementProfile(
        worker_groups=1,
        trials_per_worker=1,
        warmup_mutating=0,
        min_batch_seconds=0.001,
    )
    result = _measure(
        Factory(),
        SlowOutput(),
        profile=profile,
        roles=("candidate",),
    )
    elapsed = result.rounds[0].observations[0].elapsed_seconds
    assert result.status == "ok"
    assert elapsed is not None and elapsed >= 0.004


def test_deadline_exhaustion_returns_no_invented_observations() -> None:
    result = _measure(Factory(), Workload(), deadline=time.monotonic() - 1)
    assert result.status == "inconclusive"
    assert result.rounds == ()
    assert "budget" in (result.reason or "").lower()


def test_timed_failure_has_no_fabricated_duration() -> None:
    class FailingWorkload(Workload):
        def execute(self, phase: str, prepared: Any) -> int:
            raise RuntimeError("unexpected failure")

    result = _measure(Factory(), FailingWorkload(), roles=("candidate",))
    assert result.status == "failed"
    assert all(
        r.observations[0].status == "failed"
        and r.observations[0].elapsed_seconds is None
        for r in result.rounds
    )


@pytest.mark.parametrize("invalid", ["false", 0, 1, None, [], {}])
@pytest.mark.parametrize(
    "flag", ["readonly", "cumulative", "sync_required", "snapshot_restore"]
)
def test_phase_capabilities_reject_nonboolean_values(
    flag: str,
    invalid: Any,
) -> None:
    # Casting only bypasses the type checker to exercise untrusted runtime data.
    with pytest.raises(TypeError, match=f"PhaseCapabilities.{flag} must be bool"):
        PhaseCapabilities(**{flag: cast(bool, invalid)})


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        {"predict": None},
        {"other": "readonly"},
        {None: PhaseCapabilities()},
        {" ": PhaseCapabilities()},
    ],
)
def test_malformed_description_fails_closed_even_on_unrequested_phase(
    invalid: Any,
) -> None:
    class InvalidDescription(Workload):
        def describe(self, params: Mapping[str, Any]) -> Any:
            return invalid

    factory = Factory()
    result = _measure(
        factory,
        InvalidDescription(),
        phase="predict",
        state="reuse_fitted_readonly",
    )
    assert result.status == "failed"
    assert result.rounds == ()
    assert factory.created == []
    assert "describe()" in (result.reason or "")


@pytest.mark.parametrize("value", [None, False, 3])
def test_noncallable_description_is_an_error_not_missing_capabilities(
    value: Any,
) -> None:
    class InvalidDescription(Workload):
        describe = value

    result = _measure(Factory(), InvalidDescription())
    assert result.status == "failed"
    assert "callable" in (result.reason or "")


def test_undeclared_phase_is_not_authorized_by_present_hooks() -> None:
    class Undeclared(SnapshotWorkload):
        def describe(
            self,
            params: Mapping[str, Any],
        ) -> Mapping[str, PhaseCapabilities]:
            return {"predict": PhaseCapabilities(readonly=True)}

    factory = Factory()
    result = _measure(
        factory,
        Undeclared(),
        phase="stream",
        state="restore_snapshot",
    )
    assert result.status == "unsupported"
    assert factory.created == []


def test_sync_wraps_execute_and_output_in_the_timed_portion() -> None:
    events: list[str] = []

    class RecordingSync(SyncRequired):
        def synchronize(self, prepared: Any) -> None:
            events.append("sync")

        def execute(self, phase: str, prepared: Any) -> int:
            events.append("execute")
            return super().execute(phase, prepared)

        def output(self, outcome: int) -> ResultArtifact:
            events.append("output")
            return super().output(outcome)

    result = _measure(
        Factory(),
        RecordingSync(),
        phase="predict",
        state="reuse_fitted_readonly",
        roles=("candidate",),
        profile=MeasurementProfile(
            worker_groups=1,
            trials_per_worker=1,
            warmup_readonly=0,
            min_batch_seconds=1e-9,
        ),
    )
    assert result.status == "ok"
    assert events == ["sync", "execute", "output", "sync"]
