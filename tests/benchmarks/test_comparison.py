"""Tests of comparison policies on final, domain-independent trial results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pytest

from benchmarks.comparison import compare_results
from benchmarks.contracts import (
    ComparisonContext,
    ComparisonStatus,
    ComparisonVerdict,
    DatasetBundle,
    DatasetMetadata,
    ResultArtifact,
)
from benchmarks.execution import run_trial


class NativeModel:
    def predict(self, values: list[int]) -> list[int]:
        return [value + 1 for value in values]


class CandidateModel:
    def predict(self, values: list[int]) -> list[int]:
        return list(map(lambda value: value + 1, values))


class ModelFactory:
    def __init__(self, model_type: type) -> None:
        self.model_type = model_type
        self.created: list[Any] = []

    def create(self, params: Mapping[str, Any], *, seed: int | None) -> Any:
        model = self.model_type()
        self.created.append(model)
        return model


class PredictionWorkload:
    def __init__(self) -> None:
        self.cleaned = 0

    def prepare(
        self, subject: Any, data: DatasetBundle, phase: str, params: Mapping[str, Any]
    ) -> tuple[Any, list[int]]:
        assert phase == "predict"
        return subject, data.splits["test"]

    def execute(
        self, phase: str, prepared: tuple[Any, list[int]]
    ) -> tuple[list[int], list[int]]:
        subject, values = prepared
        return subject.predict(values), list(range(len(values)))

    def output(self, outcome: tuple[list[int], list[int]]) -> ResultArtifact:
        values, identities = outcome
        return ResultArtifact(
            payload=np.asarray(values),
            semantics="predictions",
            identities=np.asarray(identities),
        )

    def cleanup(self, prepared: tuple[Any, list[int]]) -> None:
        self.cleaned += 1


def _array_alignment_verdict(
    reference: ResultArtifact, candidate: ResultArtifact
) -> ComparisonVerdict | None:
    reference_values = np.asarray(reference.payload)
    candidate_values = np.asarray(candidate.payload)
    if reference_values.shape != candidate_values.shape:
        return ComparisonVerdict("fail", "Result shapes differ")
    if reference.identities is not None:
        reference_ids = np.asarray(reference.identities)
        candidate_ids = np.asarray(candidate.identities)
        if (
            reference_values.ndim == 0
            or reference_ids.ndim != 1
            or candidate_ids.ndim != 1
            or reference_ids.size != reference_values.shape[0]
            or candidate_ids.size != candidate_values.shape[0]
        ):
            return ComparisonVerdict("inconclusive", "Invalid identity lengths")
        if not np.array_equal(reference_ids, candidate_ids):
            return ComparisonVerdict("inconclusive", "Observation identities differ")
    return None


class ExactComparator:
    """Check observation alignment and full final predictions."""

    def compare(
        self,
        reference: ResultArtifact,
        candidate: ResultArtifact,
        context: ComparisonContext,
    ) -> ComparisonVerdict:
        mismatch = _array_alignment_verdict(reference, candidate)
        if mismatch is not None:
            return mismatch
        if not np.array_equal(reference.payload, candidate.payload):
            return ComparisonVerdict("fail", "Predictions differ")
        return ComparisonVerdict("pass")


class CloseComparator:
    """Check numeric values without broadcasting or ignoring alignment."""

    def compare(
        self,
        reference: ResultArtifact,
        candidate: ResultArtifact,
        context: ComparisonContext,
    ) -> ComparisonVerdict:
        mismatch = _array_alignment_verdict(reference, candidate)
        if mismatch is not None:
            return mismatch
        equal = np.allclose(
            reference.payload,
            candidate.payload,
            rtol=0,
            atol=context.parameters["atol"],
        )
        return ComparisonVerdict("pass" if equal else "fail")


def _compare(
    reference: ResultArtifact,
    candidate: ResultArtifact,
    comparator: Any = None,
) -> ComparisonVerdict:
    return compare_results(
        reference,
        candidate,
        comparator if comparator is not None else ExactComparator(),
        context=ComparisonContext(phase="predict"),
    )


def test_compares_two_independently_executed_pipelines() -> None:
    data = DatasetBundle(
        splits={"test": [3, 4]},
        metadata=DatasetMetadata(
            dataset_id="toy-prediction",
            source="test fixture",
            version="v1",
            split_protocol="test only",
            data_semantics="one integer observation",
            label_protocol="unlabeled",
            train_usage="no training",
        ),
    )
    workload = PredictionWorkload()
    reference = ModelFactory(NativeModel)
    candidate = ModelFactory(CandidateModel)

    results = [
        run_trial(
            factory,
            workload,
            data,
            phase="predict",
            subject_params={},
            workload_params={},
        )
        for factory in (reference, candidate)
    ]

    assert _compare(*results).status == "pass"
    assert reference.created[0] is not candidate.created[0]
    assert workload.cleaned == 2


def test_mismatched_values_or_lengths_fail_without_truncation() -> None:
    reference = ResultArtifact([1, 0], semantics="predictions")
    for wrong in ([1, 1], [1]):
        candidate = ResultArtifact(wrong, semantics="predictions")
        assert _compare(reference, candidate).status == "fail"


def test_mismatched_semantics_are_inconclusive() -> None:
    reference = ResultArtifact([1, 0], semantics="binary_labels")
    candidate = ResultArtifact([1, 0], semantics="anomaly_scores")
    verdict = _compare(reference, candidate)
    assert verdict.status == "inconclusive"
    assert "semantics" in (verdict.reason or "")


def test_observation_identities_must_match() -> None:
    reference = ResultArtifact(
        [1, 0], semantics="predictions", identities=np.array([1, 2])
    )
    absent = ResultArtifact([1, 0], semantics="predictions")
    reordered = ResultArtifact(
        [1, 0], semantics="predictions", identities=np.array([2, 1])
    )

    assert _compare(reference, absent).status == "inconclusive"
    assert _compare(reference, reordered).status == "inconclusive"


def test_comparison_policy_can_use_numeric_tolerances() -> None:
    reference = ResultArtifact(np.array([0.1, 0.2]), "anomaly_scores")
    candidate = ResultArtifact(np.array([0.1, 0.20001]), "anomaly_scores")
    verdict = compare_results(
        reference,
        candidate,
        CloseComparator(),
        context=ComparisonContext("predict", {"atol": 1e-4}),
    )
    assert verdict.status == "pass"


def test_numerical_comparison_rejects_broadcastable_shapes() -> None:
    reference = ResultArtifact(np.array([[0.1, 0.2]]), "anomaly_scores")
    candidate = ResultArtifact(np.array([0.1, 0.2]), "anomaly_scores")
    verdict = compare_results(
        reference,
        candidate,
        CloseComparator(),
        context=ComparisonContext("predict", {"atol": 1e-4}),
    )
    assert verdict.status == "fail"
    assert "shapes" in (verdict.reason or "")


def test_numerical_comparison_checks_identities() -> None:
    reference = ResultArtifact(
        np.array([0.1, 0.2]), "anomaly_scores", identities=np.array([1, 2])
    )
    candidate = ResultArtifact(
        np.array([0.1, 0.2]), "anomaly_scores", identities=np.array([2, 1])
    )
    verdict = compare_results(
        reference,
        candidate,
        CloseComparator(),
        context=ComparisonContext("predict", {"atol": 1e-4}),
    )
    assert verdict.status == "inconclusive"


def test_incorrect_identity_lengths_are_inconclusive() -> None:
    reference = ResultArtifact(
        [1, 0], semantics="predictions", identities=np.array([1])
    )
    candidate = ResultArtifact(
        [1, 0], semantics="predictions", identities=np.array([1])
    )
    assert _compare(reference, candidate).status == "inconclusive"


def test_invalid_comparison_status_is_rejected() -> None:
    class InvalidStatusComparator:
        def compare(
            self,
            reference: ResultArtifact,
            candidate: ResultArtifact,
            context: ComparisonContext,
        ) -> ComparisonVerdict:
            return ComparisonVerdict(cast(ComparisonStatus, "unknown"))

    result = ResultArtifact([1], "predictions")
    with pytest.raises(ValueError, match="Unknown comparison status"):
        _compare(result, result, InvalidStatusComparator())


def test_invalid_comparator_result_is_rejected() -> None:
    class BrokenComparator:
        def compare(
            self,
            reference: ResultArtifact,
            candidate: ResultArtifact,
            context: ComparisonContext,
        ) -> Any:
            return True

    reference = ResultArtifact([1], "predictions")
    with pytest.raises(TypeError, match="ComparisonVerdict"):
        _compare(reference, reference, BrokenComparator())
