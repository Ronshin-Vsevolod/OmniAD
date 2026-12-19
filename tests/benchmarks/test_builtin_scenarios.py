"""Contract and smoke tests for built-in real pipelines, not model quality."""

from __future__ import annotations

import ast
import csv
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import yaml

from benchmarks.cli import main
from benchmarks.config import Scenario, load_suite
from benchmarks.contracts import ComparisonContext, ResultArtifact
from benchmarks.execution import execute_prepared, prepared_trial, run_trial
from benchmarks.providers.comparators import compare_labels
from benchmarks.providers.datasets import (
    load_images,
    load_stream,
    load_tabular,
    load_text,
    load_timeseries,
)
from benchmarks.providers.workloads import (
    BatchDetectionWorkload,
    StreamingDetectionWorkload,
    TorchReconstructionWorkload,
)
from benchmarks.scenario_worker import execute_scenario
from omniad.registry import list_registered

ROOT = Path(__file__).resolve().parents[2]
SUITES = ROOT / "benchmarks" / "suites"
NATIVE = ROOT / "benchmarks" / "providers" / "native"


def test_builtin_coverage_matches_registry() -> None:
    covered = set()
    for path in SUITES.glob("*.yaml"):
        for scenario in load_suite(path).scenarios:
            candidate = scenario.subjects["candidate"]
            assert candidate.provider in {
                "benchmarks.providers.subjects:create_omniad_cpu",
                "benchmarks.providers.subjects:create_omniad_torch",
            }
            reference = scenario.subjects["reference"]
            assert reference.provider.startswith(
                "benchmarks.providers.native_subjects:"
            )
            assert reference.params["seed"] == candidate.params["seed"]
            assert scenario.device == "cpu"
            candidate_options = candidate.params["model_params"]
            if "model_params" in reference.params:
                assert reference.params["constructor"].startswith(
                    "benchmarks.providers.native."
                )
                assert reference.params["model_params"] == candidate_options
            else:
                for component in ("representation", "detector"):
                    assert reference.params[component]["constructor"].startswith(
                        "benchmarks.providers.native."
                    )
                representation = reference.params["representation"]["params"]
                detector = reference.params["detector"]["params"]
                assert all(candidate_options[k] == v for k, v in representation.items())
                assert detector == {
                    **candidate_options["detector_kwargs"],
                    "contamination": candidate_options["contamination"],
                    "threshold_strategy": candidate_options["threshold_strategy"],
                }
            covered.add(candidate.params["algorithm"])
    assert covered == set(list_registered())


def test_native_package_import_boundary() -> None:
    def permitted(module: str) -> bool:
        if module == "omniad" or module.startswith("omniad."):
            return False
        if module == "benchmarks" or module.startswith("benchmarks."):
            return module == "benchmarks.providers.native" or module.startswith(
                "benchmarks.providers.native."
            )
        return True

    for path in NATIVE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(permitted(alias.name) for alias in node.names), path
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    # Relative imports cannot climb outside the native package.
                    assert node.level <= len(path.relative_to(NATIVE).parts), path
                else:
                    assert permitted(node.module or ""), path


@pytest.mark.parametrize(
    "loader", [load_tabular, load_text, load_timeseries, load_images, load_stream]
)
def test_dataset_reproducibility_and_holdout(loader) -> None:
    params = {"n_samples": 40, "seed": 42, "train_fraction": 0.75}
    first, second = loader(params), loader(params)
    assert first.metadata == second.metadata
    assert first.metadata.version != loader({**params, "seed": 43}).metadata.version
    assert len(first.splits["train"]) == 30
    assert len(first.splits["test"]) == len(first.targets["test"]) == 10
    assert set(first.targets) == {"test"}
    for part in first.splits:
        assert np.array_equal(first.splits[part], second.splits[part])


def test_binary_comparator_rejects_shape_values_and_identity_mismatch() -> None:
    ref = ResultArtifact(np.array([0, 1]), "binary_labels", (4, 5))
    context = ComparisonContext("predict")
    assert compare_labels(ref, ref, context).status == "pass"
    incomplete = ResultArtifact(np.array([0]), "binary_labels", (4, 5))
    assert compare_labels(incomplete, incomplete, context).status == "fail"
    duplicated = ResultArtifact(np.array([0, 1]), "binary_labels", (4, 4))
    assert compare_labels(duplicated, duplicated, context).status == "fail"
    for payload, ids in [
        ([0], (4,)),
        ([[0, 1]], (4, 5)),
        ([0, 1], (5, 4)),
        ([0, 2], (4, 5)),
        ([0, 0], (4, 5)),
    ]:
        other = ResultArtifact(np.array(payload), "binary_labels", ids)
        assert compare_labels(ref, other, context).status == "fail"


def test_stream_workload_predicts_before_updating_each_event() -> None:
    calls = []

    class Model:
        def fit(self, X):
            calls.append(("fit", len(X)))

        def predict(self, X):
            calls.append(("predict", X[0].copy()))
            return np.array([0])

        def partial_fit(self, row):
            calls.append(("update", row.copy()))

    data = load_stream({"n_samples": 20})
    workload = StreamingDetectionWorkload()
    prepared = workload.prepare(Model(), data, "stream", {})
    output = workload.execute("stream", prepared)
    assert calls[0] == ("fit", len(data.splits["train"]))
    assert len(calls) == 1 + 2 * len(data.splits["test"])
    for index, row in enumerate(data.splits["test"]):
        predict, update = calls[1 + 2 * index : 3 + 2 * index]
        assert predict[0] == "predict"
        assert update[0] == "update"
        np.testing.assert_array_equal(predict[1], row)
        np.testing.assert_array_equal(update[1], row)
    assert output.identities == tuple(range(14, 20))
    assert "after predicting" in data.metadata.train_usage


def test_window_identities_describe_last_points() -> None:
    data = load_timeseries({"n_samples": 40})
    workload = BatchDetectionWorkload()
    prepared = workload.prepare(object(), data, "fit", {"window_size": 3})
    assert prepared.identities == tuple(range(30, 40))


class _IntSubclass(int):
    pass


@pytest.mark.parametrize("value", [True, False, 1.0, "1", _IntSubclass(1)])
def test_workload_rejects_noninteger_partition_parameters(value) -> None:
    data = load_timeseries({"n_samples": 40})
    workload = BatchDetectionWorkload()
    invalid = replace(
        data,
        metadata=replace(
            data.metadata, properties={**data.metadata.properties, "test_start": value}
        ),
    )
    with pytest.raises(ValueError, match="test_start"):
        workload.prepare(object(), invalid, "fit", {})
    with pytest.raises(ValueError, match="window_size"):
        workload.prepare(object(), data, "fit", {"window_size": value})


def test_fit_verification_is_outside_measured_execution() -> None:
    calls = []

    class Model:
        def fit(self, X):
            calls.append("fit")

        def predict(self, X):
            calls.append("predict")
            return np.zeros(len(X), dtype=int)

    class Factory:
        def create(self, params, *, seed):
            return Model()

    data = load_tabular({"n_samples": 20})
    workload = BatchDetectionWorkload()
    with prepared_trial(
        Factory(),
        workload,
        data,
        phase="fit",
        subject_params={},
        workload_params={},
        seed=42,
    ) as state:
        result = execute_prepared(workload, "fit", state)
        assert result.semantics == "fitted_state"
        assert calls == ["fit"]
    calls.clear()
    result = run_trial(
        Factory(),
        workload,
        data,
        phase="fit",
        subject_params={},
        workload_params={},
        seed=42,
    )
    assert calls == ["fit", "predict"]
    assert result.semantics == "binary_labels"
    assert len(result.payload) == len(data.splits["test"])


@pytest.mark.parametrize("suite_name", ["tabular", "text"])
def test_builtin_cli_produces_valid_paired_report(tmp_path, suite_name) -> None:
    document = yaml.safe_load((SUITES / f"{suite_name}.yaml").read_text())
    document["measurement_profiles"]["pilot"].update(
        worker_groups=1, trials_per_worker=1, min_batch_seconds=1e-9
    )
    scenario = document["scenarios"][0]
    scenario["dataset"]["params"]["n_samples"] = 100
    reference = scenario["subjects"]["reference"]["params"]
    candidate = scenario["subjects"]["candidate"]["params"]
    if suite_name == "tabular":
        reference["model_params"]["n_estimators"] = 8
        candidate["model_params"]["n_estimators"] = 8
    else:
        reference["detector"]["params"]["n_estimators"] = 8
        candidate["model_params"]["detector_kwargs"]["n_estimators"] = 8
    config = tmp_path / "suite.yaml"
    config.write_text(yaml.safe_dump(document), encoding="utf-8")
    output = tmp_path / "results"
    assert main(["validate", str(config)]) == 0
    assert main(["plan", str(config)]) == 0
    assert main(["run", str(config), "--output", str(output)]) == 0
    (run_dir,) = output.iterdir()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    record = json.loads((run_dir / "scenarios" / "0000.json").read_text())
    execution = record["execution"]
    assert {c["phase"] for c in execution["comparisons"]} == {"fit", "predict"}
    assert all(c["status"] == "pass" for c in execution["comparisons"])
    with (run_dir / "reports" / "paired.csv").open(newline="") as source:
        assert len(list(csv.DictReader(source))) == 2
    assert main(["report", str(run_dir)]) == 0


def _functional_only(suite_name: str) -> Scenario:
    scenario = load_suite(SUITES / f"{suite_name}.yaml").scenarios[0]
    return scenario.model_copy(
        update={
            "measurement": scenario.measurement.model_copy(update={"timing": False})
        }
    )


@pytest.mark.parametrize(
    ("suite_name", "dependency"),
    [("streaming", "river"), ("timeseries", "torch"), ("cv", "torch")],
)
def test_optional_pipeline_equivalence(suite_name, dependency) -> None:
    pytest.importorskip(dependency)
    scenario = _functional_only(suite_name)
    if dependency == "torch":
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            execution = execute_scenario(scenario)
        finally:
            torch.set_num_threads(previous)
    else:
        execution = execute_scenario(scenario)
    assert execution.status == "completed", execution.model_dump()
    assert execution.comparisons
    assert all(c.status == "pass" for c in execution.comparisons)


@pytest.mark.parametrize(
    ("suite_name", "loader"),
    [("timeseries", load_timeseries), ("cv", load_images)],
)
def test_torch_readonly_predict_preserves_fitted_state(suite_name, loader) -> None:
    torch = pytest.importorskip("torch")
    scenario = load_suite(SUITES / f"{suite_name}.yaml").scenarios[0]
    data = loader(scenario.dataset.params)
    workload = TorchReconstructionWorkload()
    workload_params = scenario.execution_params(scenario.workload)
    capabilities = workload.describe(workload_params)
    assert capabilities["predict"].readonly
    assert not capabilities["fit"].readonly
    assert not capabilities["fit"].sync_required
    assert not hasattr(BatchDetectionWorkload(), "describe")
    assert not hasattr(StreamingDetectionWorkload(), "describe")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for subject in scenario.subjects.values():
            module, name = subject.provider.split(":")
            factory = getattr(import_module(module), name)
            model = factory(
                scenario.execution_params(subject),
                seed=subject.params["seed"],
            )
            state = workload.prepare(model, data, "predict", workload_params)
            weights = {
                name: tensor.detach().clone()
                for name, tensor in model.model.state_dict().items()
            }
            threshold = getattr(model, "threshold_", getattr(model, "threshold", None))
            source = state.test.copy()
            assert not model.model.training
            first = workload.execute("predict", state)
            expected = first.payload.copy()
            for _ in range(3):
                actual = workload.execute("predict", state)
                np.testing.assert_array_equal(actual.payload, expected)
                assert actual.identities == first.identities
            np.testing.assert_array_equal(first.payload, expected)
            np.testing.assert_array_equal(state.test, source)
            assert not model.model.training
            assert (
                getattr(model, "threshold_", getattr(model, "threshold", None))
                == threshold
            )
            for key, tensor in model.model.state_dict().items():
                assert torch.equal(tensor, weights[key])
            workload.cleanup(state)
    finally:
        torch.set_num_threads(previous)


def test_bert_uses_local_independent_pipeline(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertModel, BertTokenizer

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model_dir = tmp_path / "bert"
    model_dir.mkdir()
    vocab = model_dir / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nuser\nerror\nlogin\n",
        encoding="utf-8",
    )
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(model_dir)
    BertModel(
        BertConfig(
            vocab_size=8,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
        )
    ).save_pretrained(model_dir)
    scenario = _functional_only("bert")
    reference = scenario.subjects["reference"].params["representation"]["params"]
    reference["model_name"] = str(model_dir)
    scenario.subjects["candidate"].params["model_params"]["model_name"] = str(model_dir)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        execution = execute_scenario(scenario)
    finally:
        torch.set_num_threads(previous)
    assert execution.status == "completed", execution.model_dump()
    assert execution.comparisons
    assert all(c.status == "pass" for c in execution.comparisons)
