"""Small importable providers for testing benchmark worker behavior."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from benchmarks.contracts import (
    ComparisonContext,
    ComparisonVerdict,
    DatasetBundle,
    DatasetMetadata,
    PhaseCapabilities,
    ResultArtifact,
)

_creations = 0


@dataclass(frozen=True)
class Payload:
    """A user result whose value is not directly JSON-serializable."""

    values: tuple[int, ...]


class Dataset:
    def load(self, params: Mapping[str, Any]) -> DatasetBundle:
        # Deliberately mutate nested user input to test isolation.
        params["nested"]["modified"] = True
        return DatasetBundle(
            splits={"train": [1, 2], "test": [3, 4]},
            metadata=DatasetMetadata(
                dataset_id="small",
                source="unit fixture",
                version="v1",
                split_protocol="fixed",
                data_semantics="one integer",
                label_protocol="unlabeled",
                train_usage="train only",
            ),
        )


def load_data(params: Mapping[str, Any]) -> DatasetBundle:
    print("user provider stdout must not corrupt the wire protocol")
    return Dataset().load(params)


class Model:
    def __init__(self, serial: int, offset: int) -> None:
        self.serial = serial
        self.offset = offset
        self.trained = False

    def fit(self, values: list[int]) -> None:
        self.trained = True

    def predict(self, values: list[int]) -> Payload:
        assert self.trained
        return Payload(tuple(value + self.offset for value in values))


def make_subject(params: Mapping[str, Any], *, seed: int | None) -> Model:
    global _creations
    _creations += 1
    params["nested"]["modified"] = True
    return Model(_creations, params["offset"])


class SubjectFactory:
    def create(self, params: Mapping[str, Any], *, seed: int | None) -> Model:
        return make_subject(params, seed=seed)


class Workload:
    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        """Predict operates on fitted state without modifying it."""
        return {"predict": PhaseCapabilities(readonly=True)}

    def prepare(
        self,
        subject: Model,
        data: DatasetBundle,
        phase: str,
        params: Mapping[str, Any],
    ) -> tuple[Model, list[int], str]:
        params["nested"]["modified"] = True
        if phase == "predict":
            subject.fit(data.splits["train"])
            return subject, data.splits["test"], phase
        return subject, data.splits["train"], phase

    def execute(self, phase: str, prepared: tuple[Model, list[int], str]) -> Any:
        subject, values, _ = prepared
        if phase == "fit":
            subject.fit(values)
            return Payload(tuple(values))
        if phase == "predict":
            return subject.predict(values)
        raise ValueError(f"Unsupported phase: {phase}")

    def output(self, outcome: Payload) -> ResultArtifact:
        return ResultArtifact(
            outcome, semantics="integer_values", metadata={"device": "cpu"}
        )

    def cleanup(self, prepared: tuple[Model, list[int], str]) -> None:
        pass


def make_workload() -> Workload:
    return Workload()


class ProviderNamespace:
    workload_factory = staticmethod(make_workload)


def compare_equal(
    reference: ResultArtifact,
    candidate: ResultArtifact,
    context: ComparisonContext,
) -> ComparisonVerdict:
    equal = reference.payload == candidate.payload
    return ComparisonVerdict(
        "pass" if equal else "fail",
        reason=None if equal else "Different values",
    )


class EqualComparator:
    def compare(
        self,
        reference: ResultArtifact,
        candidate: ResultArtifact,
        context: ComparisonContext,
    ) -> ComparisonVerdict:
        return compare_equal(reference, candidate, context)


class InvalidWorkload:
    pass


class IdentityWorkload(Workload):
    def execute(self, phase: str, prepared: tuple[Model, list[int], str]) -> Any:
        return Payload((prepared[0].serial,))

    def output(self, outcome: Payload) -> ResultArtifact:
        return ResultArtifact(outcome, semantics=f"creation_{outcome.values[0]}")


class BrokenWorkload(Workload):
    def execute(self, phase: str, prepared: tuple[Model, list[int], str]) -> Any:
        raise RuntimeError("expected fixture failure")


def slow_data(params: Mapping[str, Any]) -> DatasetBundle:
    time.sleep(1)
    return Dataset().load(params)


class ExitAfterFirstTrial(Workload):
    """With one role and fit only: functional check, first timing, then exit."""

    def execute(self, phase: str, prepared: tuple[Model, list[int], str]) -> Any:
        if prepared[0].serial >= 3:
            os._exit(7)
        return super().execute(phase, prepared)


class TimeoutAfterFirstTrial(Workload):
    def execute(self, phase: str, prepared: tuple[Model, list[int], str]) -> Any:
        if prepared[0].serial >= 3:
            time.sleep(30)
        return super().execute(phase, prepared)
