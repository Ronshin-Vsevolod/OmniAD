"""Contract tests for domain-independent benchmark datasets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from benchmarks.contracts import DatasetBundle, DatasetMetadata, DatasetProvider


def _metadata(**changes: Any) -> DatasetMetadata:
    fields: dict[str, Any] = {
        "dataset_id": "fixture",
        "source": "test generator",
        "version": "generator-v1/seed=7",
        "split_protocol": "fixed named partitions",
        "data_semantics": "one arbitrary observation",
        "label_protocol": "no targets supplied",
        "train_usage": "train only; no evaluation labels during fit",
    }
    fields.update(changes)
    return DatasetMetadata(**fields)


@pytest.mark.parametrize(
    "name",
    [
        "dataset_id",
        "source",
        "version",
        "split_protocol",
        "data_semantics",
        "label_protocol",
        "train_usage",
    ],
)
def test_metadata_requires_explicit_provenance(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        _metadata(**{name: "  "})


def test_metadata_cannot_be_an_unstructured_mapping() -> None:
    with pytest.raises(TypeError, match="DatasetMetadata"):
        DatasetBundle(splits={"test": [1]}, metadata={})  # type: ignore[arg-type]


def test_dataset_preserves_domains_and_declared_partitions() -> None:
    graph = {"nodes": ["a", "b"], "edges": [("a", "b")]}
    metadata = _metadata(
        domain="graph",
        properties={"edge_direction": "directed"},
        split_protocol="one transductive graph; no train/test split",
        train_usage="graph observations available; labels withheld from fit",
    )
    dataset = DatasetBundle(splits={"graph": graph}, metadata=metadata)

    assert dataset.splits["graph"] is graph
    assert set(dataset.splits) == {"graph"}
    assert dataset.targets == {}
    with pytest.raises(KeyError):
        _ = dataset.splits["test"]


def test_bundle_mappings_are_frozen_without_copying_values() -> None:
    samples = [1, 2, 3]
    labels = [0, 1, 0]
    splits = {"test": samples}
    targets = {"test": labels}
    properties = {"units": "events"}
    metadata = _metadata(properties=properties)
    dataset = DatasetBundle(splits=splits, targets=targets, metadata=metadata)

    splits["train"] = [4]
    targets.clear()
    properties["units"] = "requests"
    assert list(dataset.splits) == ["test"]
    assert dataset.splits["test"] is samples
    assert dataset.targets["test"] is labels
    assert metadata.properties["units"] == "events"
    with pytest.raises(TypeError):
        dataset.splits["train"] = []  # type: ignore[index]
    with pytest.raises(TypeError):
        dataset.targets["test"] = []  # type: ignore[index]
    with pytest.raises(TypeError):
        metadata.properties["units"] = "samples"  # type: ignore[index]


@pytest.mark.parametrize(
    ("splits", "targets", "message"),
    [
        ({}, {}, "at least one"),
        ({"": [1]}, {}, "non-empty strings"),
        ({"train": [1]}, {"": [0]}, "non-empty strings"),
    ],
)
def test_bundle_rejects_invalid_partition_structure(
    splits: dict[str, Any], targets: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DatasetBundle(splits=splits, targets=targets, metadata=_metadata())


def test_targets_can_have_domain_specific_names() -> None:
    labels = {"a": 1, "b": 0}
    dataset = DatasetBundle(
        splits={"graph": {"nodes": ["a", "b"]}},
        targets={"node_labels": labels},
        metadata=_metadata(
            data_semantics="one graph node",
            label_protocol="binary node labels, indexed by node ID",
        ),
    )

    assert dataset.targets["node_labels"] is labels


def test_external_dataset_provider_uses_the_same_contract() -> None:
    class EventProvider:
        def load(self, params: Mapping[str, Any]) -> DatasetBundle:
            return DatasetBundle(
                splits={"stream": [{"value": 1}, {"value": 2}]},
                metadata=_metadata(
                    dataset_id=str(params["id"]),
                    split_protocol="chronological stream, no random split",
                    data_semantics="one ordered event",
                    train_usage="unlabeled prequential observations",
                ),
            )

    provider: DatasetProvider = EventProvider()
    dataset = provider.load({"id": "stream-fixture"})
    assert dataset.metadata.dataset_id == "stream-fixture"
    assert [event["value"] for event in dataset.splits["stream"]] == [1, 2]
