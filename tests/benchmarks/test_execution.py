"""Tests of the domain-independent benchmark execution lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pytest

from benchmarks.contracts import DatasetBundle, DatasetMetadata, ResultArtifact
from benchmarks.execution import execute_prepared, prepared_trial, run_trial


class ReferenceModel:
    """Minimal independent reference implementation."""

    def fit(self, texts: list[str]) -> None:
        self.threshold = max(map(len, texts))

    def predict_scores(self, texts: list[str]) -> list[int]:
        return [len(text) - self.threshold for text in texts]


class CandidateModel:
    """Same task using a different implementation."""

    def fit(self, texts: list[str]) -> None:
        self.threshold = sorted(len(text) for text in texts)[-1]

    def predict_scores(self, texts: list[str]) -> list[int]:
        return list(map(lambda text: len(text) - self.threshold, texts))


class Factory:
    def __init__(self, model_type: type) -> None:
        self.model_type = model_type
        self.created: list[Any] = []
        self.seeds: list[int | None] = []

    def create(self, params: Mapping[str, Any], *, seed: int | None) -> Any:
        self.seeds.append(seed)
        model = self.model_type()
        self.created.append(model)
        return model


class TextWorkload:
    def __init__(self) -> None:
        self.cleaned = 0

    def prepare(
        self, subject: Any, data: DatasetBundle, phase: str, params: Mapping[str, Any]
    ) -> tuple[Any, Any]:
        if phase == "predict":
            subject.fit(data.splits["train"])
            return subject, data.splits["test"]
        if phase == "fit":
            return subject, data.splits["train"]
        raise ValueError(f"Unsupported phase: {phase}")

    def execute(self, phase: str, prepared: tuple[Any, Any]) -> Any:
        subject, texts = prepared
        if phase == "fit":
            subject.fit(texts)
            return {"threshold": subject.threshold}
        return subject.predict_scores(texts)

    def output(self, outcome: Any) -> ResultArtifact:
        if isinstance(outcome, dict):
            return ResultArtifact(outcome, semantics="trained_state")
        return ResultArtifact(
            [int(score > 0) for score in outcome], semantics="binary_labels"
        )

    def cleanup(self, prepared: tuple[Any, Any]) -> None:
        self.cleaned += 1


def _dataset() -> DatasetBundle:
    return DatasetBundle(
        splits={"train": ["a", "abcd"], "test": ["abcde", "xy"]},
        metadata=DatasetMetadata(
            dataset_id="toy-text",
            source="test fixture",
            version="v1",
            split_protocol="fixed train/test",
            data_semantics="one text document",
            label_protocol="unlabeled",
            train_usage="fit on train only",
        ),
    )


def test_independent_subjects_produce_same_user_result() -> None:
    data = _dataset()
    workload = TextWorkload()
    reference = Factory(ReferenceModel)
    candidate = Factory(CandidateModel)

    outcomes = [
        run_trial(
            provider,
            workload,
            data,
            phase="predict",
            subject_params={},
            workload_params={},
            seed=42,
        )
        for provider in (reference, candidate)
    ]

    assert outcomes[0].payload == outcomes[1].payload == [1, 0]
    assert all(outcome.semantics == "binary_labels" for outcome in outcomes)
    assert reference.seeds == candidate.seeds == [42]
    assert reference.created[0] is not candidate.created[0]
    assert workload.cleaned == 2


def test_each_fit_trial_creates_new_state() -> None:
    factory = Factory(ReferenceModel)
    workload = TextWorkload()
    results = [
        run_trial(
            factory,
            workload,
            _dataset(),
            phase="fit",
            subject_params={},
            workload_params={},
        )
        for _ in range(2)
    ]

    assert [item.payload for item in results] == [{"threshold": 4}] * 2
    assert factory.created[0] is not factory.created[1]
    assert workload.cleaned == 2


def test_execute_prepared_includes_output_conversion() -> None:
    model = ReferenceModel()
    workload = TextWorkload()
    prepared = workload.prepare(model, _dataset(), "predict", {})

    assert execute_prepared(workload, "predict", prepared).payload == [1, 0]


def test_prepared_trial_separates_setup_from_user_operation() -> None:
    factory = Factory(ReferenceModel)
    workload = TextWorkload()
    with prepared_trial(
        factory,
        workload,
        _dataset(),
        phase="predict",
        subject_params={},
        workload_params={},
    ) as prepared:
        assert len(factory.created) == 1
        assert workload.cleaned == 0
        # The workload guarantees that this predict phase is read-only.
        first = execute_prepared(workload, "predict", prepared)
        second = execute_prepared(workload, "predict", prepared)
        assert first.payload == second.payload == [1, 0]
        assert workload.cleaned == 0

    assert workload.cleaned == 1


def test_prepare_failure_is_not_cleaned_twice() -> None:
    class FailingPrepare(TextWorkload):
        def prepare(
            self,
            subject: Any,
            data: DatasetBundle,
            phase: str,
            params: Mapping[str, Any],
        ) -> Any:
            raise RuntimeError("setup failed")

        def cleanup(self, prepared: Any) -> None:
            raise AssertionError("partial prepare must clean up its own state")

    with pytest.raises(RuntimeError, match="setup failed"):
        run_trial(
            Factory(ReferenceModel),
            FailingPrepare(),
            _dataset(),
            phase="predict",
            subject_params={},
            workload_params={},
        )


def test_cleanup_runs_when_execution_fails() -> None:
    class BrokenWorkload(TextWorkload):
        def execute(self, phase: str, prepared: tuple[Any, Any]) -> Any:
            raise RuntimeError("model failed")

    workload = BrokenWorkload()
    with pytest.raises(RuntimeError, match="model failed"):
        run_trial(
            Factory(ReferenceModel),
            workload,
            _dataset(),
            phase="predict",
            subject_params={},
            workload_params={},
        )
    assert workload.cleaned == 1


def test_execution_error_is_preserved_if_cleanup_also_fails() -> None:
    class BrokenWorkload(TextWorkload):
        def execute(self, phase: str, prepared: tuple[Any, Any]) -> Any:
            raise RuntimeError("model failed")

        def cleanup(self, prepared: tuple[Any, Any]) -> None:
            self.cleaned += 1
            raise OSError("cleanup failed")

    workload = BrokenWorkload()
    with pytest.raises(RuntimeError, match="model failed") as error:
        run_trial(
            Factory(ReferenceModel),
            workload,
            _dataset(),
            phase="predict",
            subject_params={},
            workload_params={},
        )

    assert workload.cleaned == 1
    assert isinstance(error.value.__cause__, OSError)
    assert str(error.value.__cause__) == "cleanup failed"


def test_cleanup_error_is_propagated_after_success() -> None:
    class BrokenCleanup(TextWorkload):
        def cleanup(self, prepared: tuple[Any, Any]) -> None:
            self.cleaned += 1
            raise OSError("cleanup failed")

    workload = BrokenCleanup()
    with pytest.raises(OSError, match="cleanup failed"):
        run_trial(
            Factory(ReferenceModel),
            workload,
            _dataset(),
            phase="predict",
            subject_params={},
            workload_params={},
        )
    assert workload.cleaned == 1


def test_invalid_output_is_rejected_and_cleaned() -> None:
    class BrokenOutput(TextWorkload):
        def output(self, outcome: Any) -> Any:
            return outcome

    workload = BrokenOutput()
    with pytest.raises(TypeError, match="ResultArtifact"):
        run_trial(
            Factory(ReferenceModel),
            workload,
            _dataset(),
            phase="predict",
            subject_params={},
            workload_params={},
        )
    assert workload.cleaned == 1


def test_custom_python_objects_remain_opaque_to_execution() -> None:
    @dataclass(frozen=True)
    class Event:
        name: str
        values: tuple[int, ...]

    class EventModel:
        def transform(self, event: Event) -> Event:
            return Event(event.name.upper(), event.values)

    class EventWorkload:
        def prepare(
            self,
            subject: Any,
            data: DatasetBundle,
            phase: str,
            params: Mapping[str, Any],
        ) -> tuple[Any, Event]:
            return subject, data.splits["events"]

        def execute(self, phase: str, prepared: tuple[Any, Event]) -> Event:
            subject, event = prepared
            return subject.transform(event)

        def output(self, outcome: Event) -> ResultArtifact:
            return ResultArtifact(outcome, semantics="event")

        def cleanup(self, prepared: tuple[Any, Event]) -> None:
            pass

    event = Event("anomaly", (3, 7))
    result = run_trial(
        Factory(EventModel),
        EventWorkload(),
        DatasetBundle(
            splits={"events": event},
            metadata=DatasetMetadata(
                dataset_id="toy-event",
                source="test fixture",
                version="v1",
                split_protocol="events only",
                data_semantics="one structured event",
                label_protocol="unlabeled",
                train_usage="no training",
            ),
        ),
        phase="transform",
        subject_params={},
        workload_params={},
    )
    assert result.payload == Event("ANOMALY", (3, 7))


def test_stateful_stream_trials_have_independent_initial_states() -> None:
    class Counter:
        def __init__(self) -> None:
            self.total = 0

        def update(self, value: int) -> int:
            self.total += value
            return self.total

    class StreamWorkload:
        def __init__(self) -> None:
            self.prepared_queues: list[list[int]] = []
            self.cleaned = 0

        def prepare(
            self,
            subject: Any,
            data: DatasetBundle,
            phase: str,
            params: Mapping[str, Any],
        ) -> tuple[Counter, list[int]]:
            assert phase == "stream"
            queue = list(data.splits["stream"])
            self.prepared_queues.append(queue)
            return subject, queue

        def execute(self, phase: str, prepared: tuple[Counter, list[int]]) -> list[int]:
            subject, queue = prepared
            results = []
            while queue:
                results.append(subject.update(queue.pop(0)))
            return results

        def output(self, outcome: list[int]) -> ResultArtifact:
            return ResultArtifact(outcome, semantics="running_totals")

        def cleanup(self, prepared: tuple[Counter, list[int]]) -> None:
            self.cleaned += 1

    events = [2, 3, 1]
    data = DatasetBundle(
        splits={"stream": events},
        metadata=DatasetMetadata(
            dataset_id="toy-stream",
            source="test fixture",
            version="v1",
            split_protocol="fixed chronological stream",
            data_semantics="one ordered integer event",
            label_protocol="unlabeled",
            train_usage="online updates only, no evaluation labels",
        ),
    )
    factory = Factory(Counter)
    workload = StreamWorkload()

    results = [
        run_trial(
            factory,
            workload,
            data,
            phase="stream",
            subject_params={},
            workload_params={},
            seed=7,
        )
        for _ in range(2)
    ]

    assert [result.payload for result in results] == [[2, 5, 6], [2, 5, 6]]
    assert events == [2, 3, 1]
    assert data.splits["stream"] is events
    assert factory.created[0] is not factory.created[1]
    assert factory.created[0].total == factory.created[1].total == 6
    assert workload.prepared_queues[0] is not workload.prepared_queues[1]
    assert workload.cleaned == 2


def test_trial_parameters_are_readonly_at_top_level() -> None:
    class InspectingFactory(Factory):
        def create(self, params: Mapping[str, Any], *, seed: int | None) -> Any:
            with pytest.raises(TypeError):
                params["unexpected"] = True  # type: ignore[index]
            return super().create(params, seed=seed)

    class InspectingWorkload(TextWorkload):
        def prepare(
            self,
            subject: Any,
            data: DatasetBundle,
            phase: str,
            params: Mapping[str, Any],
        ) -> tuple[Any, Any]:
            with pytest.raises(TypeError):
                params["unexpected"] = True  # type: ignore[index]
            return super().prepare(subject, data, phase, params)

    subject_params = {"model": "reference"}
    workload_params = {"batch_size": 2}
    result = run_trial(
        InspectingFactory(ReferenceModel),
        InspectingWorkload(),
        _dataset(),
        phase="predict",
        subject_params=subject_params,
        workload_params=workload_params,
    )

    assert result.payload == [1, 0]
    assert subject_params == {"model": "reference"}
    assert workload_params == {"batch_size": 2}
