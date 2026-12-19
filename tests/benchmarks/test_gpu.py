"""GPU provider, workload and real-device integration contracts.

Hardware-independent tests exercise the same resolved scenarios as the real
suite. Only the slow tests claim observed CUDA placement and label parity.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmarks.config import MeasurementProfile, Scenario, load_suite
from benchmarks.contracts import ResultArtifact, UnsupportedExecutionError
from benchmarks.metrics import metric_availability
from benchmarks.provider_loading import optional_dependency_boundary
from benchmarks.providers.datasets import load_tabular
from benchmarks.providers.native.pipeline import NativeDetectionPipeline
from benchmarks.providers.native_subjects import create_native_cpu
from benchmarks.providers.subjects import create_omniad_cpu
from benchmarks.providers.workloads import (
    BatchDetectionWorkload,
    TorchBatchDetectionWorkload,
    TorchReconstructionWorkload,
)
from benchmarks.scenario_worker import (
    _dataset_provider,
    _subject_provider,
    _workload,
    execute_scenario,
)

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
GPU_SUITE = ROOT / "gpu_suite.yaml"


def test_gpu_suite_changes_device_not_mathematical_task() -> None:
    gpu = load_suite(GPU_SUITE)
    cpu = load_suite(
        *(
            ROOT / "suites" / f"{name}.yaml"
            for name in (
                "timeseries",
                "cv",
                "bert",
            )
        )
    )
    cases = {scenario.name: scenario for scenario in cpu.scenarios}
    assert len(gpu.scenarios) == 3
    for scenario in gpu.scenarios:
        original = cases[scenario.name.removesuffix("-cuda")]
        assert scenario.device == "cuda:0"
        assert original.device == "cpu"
        assert scenario.dataset == original.dataset
        assert scenario.subjects == original.subjects
        assert scenario.workload == original.workload
        assert scenario.compare == original.compare
        assert scenario.metrics == original.metrics
        assert "device" not in scenario.workload.params
        assert scenario.execution_params(scenario.workload)["device"] == scenario.device
        for spec in scenario.subjects.values():
            assert "device" not in spec.params
            assert "device" not in spec.params.get("model_params", {})
            assert scenario.execution_params(spec)["device"] == scenario.device


def test_conflicting_device_parameter_rejected() -> None:
    scenario = load_suite(GPU_SUITE).scenarios[0].model_dump()
    scenario["workload"]["params"]["device"] = "cuda:1"
    with pytest.raises(ValueError, match="scenario level"):
        Scenario.model_validate(scenario)


def test_cpu_only_factories_reject_cuda() -> None:
    scenario = load_suite(ROOT / "suites" / "tabular.yaml").scenarios[0]
    params = scenario.execution_params(scenario.subjects["reference"])
    with pytest.raises(UnsupportedExecutionError):
        create_native_cpu({**params, "device": "cuda:0"}, seed=42)
    params = scenario.execution_params(scenario.subjects["candidate"])
    with pytest.raises(UnsupportedExecutionError):
        create_omniad_cpu({**params, "device": "cuda:0"}, seed=42)


def test_optional_dependency_boundary_keeps_project_errors_distinct() -> None:
    with pytest.raises(UnsupportedExecutionError, match="missing_backend"):
        with optional_dependency_boundary("benchmarks.providers.native.example"):
            raise ModuleNotFoundError(name="missing_backend")
    with pytest.raises(ModuleNotFoundError):
        with optional_dependency_boundary("missing_provider"):
            raise ModuleNotFoundError(name="missing_provider")
    with pytest.raises(ModuleNotFoundError):
        with optional_dependency_boundary():
            raise ModuleNotFoundError(name="omniad.internal_typo")
    with pytest.raises(NotImplementedError):
        with optional_dependency_boundary():
            raise NotImplementedError("ordinary defect")


def test_cuda_unavailable_is_unsupported(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    scenario = load_suite(GPU_SUITE).scenarios[0]
    result = execute_scenario(scenario)
    assert result.status == "partial"
    assert result.phases
    assert all(phase.status == "unsupported" for phase in result.phases)
    assert not result.measurements
    assert all(verdict.status != "pass" for verdict in result.comparisons)
    assert metric_availability(scenario, result)[0].status == "unsupported"


def test_torch_workload_capabilities_depend_on_configuration() -> None:
    for workload in (TorchBatchDetectionWorkload(), TorchReconstructionWorkload()):
        cpu = workload.describe({"device": "cpu"})
        cuda = workload.describe({"device": "cuda:1"})
        assert all(not capability.sync_required for capability in cpu.values())
        assert all(capability.sync_required for capability in cuda.values())
    reconstruction = TorchReconstructionWorkload().describe({"device": "cuda:1"})
    batch = TorchBatchDetectionWorkload().describe({"device": "cpu"})
    assert reconstruction["predict"].readonly
    assert not batch["predict"].readonly


def test_cuda_hook_uses_exact_prepared_device(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    devices: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", devices.append)
    data = load_tabular({"n_samples": 20})
    workload = TorchBatchDetectionWorkload()
    prepared = workload.prepare(object(), data, "fit", {"device": "cuda:1"})
    workload.synchronize(prepared)
    assert devices == ["cuda:1"]
    prepared.device = "cpu"
    workload.synchronize(prepared)
    assert devices == ["cuda:1"]


def test_functional_verification_rejects_cpu_fallback(monkeypatch) -> None:
    torch = pytest.importorskip("torch")

    class Model:
        backend_model = torch.nn.Linear(1, 1, device="cpu")

    workload = TorchBatchDetectionWorkload()
    monkeypatch.setattr(workload, "synchronize", lambda prepared: None)
    data = load_tabular({"n_samples": 20})
    prepared = workload.prepare(Model(), data, "fit", {"device": "cuda:0"})
    artifact = ResultArtifact(np.zeros(len(prepared.test)), "binary_labels")
    with pytest.raises(RuntimeError, match="observed 'cpu'"):
        workload.verification_output("predict", prepared, artifact)


def test_builtin_workload_requires_explicit_test_start() -> None:
    data = load_tabular({"n_samples": 20})
    data = replace(data, metadata=replace(data.metadata, properties={}))
    with pytest.raises(KeyError, match="test_start"):
        BatchDetectionWorkload().prepare(object(), data, "fit", {})


def test_native_pipeline_composes_supplied_detector() -> None:
    class Representation:
        def fit_transform(self, X):
            return X + 10

        def transform(self, X):
            return X + 20

    class Detector:
        def fit(self, X):
            self.training = X

        def predict_score(self, X):
            return X * 2

        def predict(self, X):
            return X > 21

    detector = Detector()
    pipeline = NativeDetectionPipeline(Representation(), detector)
    X = np.array([1, 2])
    pipeline.fit(X)
    np.testing.assert_array_equal(detector.training, [11, 12])
    np.testing.assert_array_equal(pipeline.predict_score(X), [42, 44])
    np.testing.assert_array_equal(pipeline.predict(X), [False, True])


@pytest.mark.slow
@pytest.mark.parametrize("index", [0, 1, 2])
def test_real_cuda_pipeline(index, tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware required")

    scenario = load_suite(GPU_SUITE).scenarios[index]
    if index == 2:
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
        representation = scenario.subjects["reference"].params["representation"]
        representation["params"]["model_name"] = str(model_dir)
        scenario.subjects["candidate"].params["model_params"]["model_name"] = str(
            model_dir
        )

    # Check all model parameters and buffers, not the requested configuration.
    data = _dataset_provider(scenario.dataset.provider).load(scenario.dataset.params)
    for spec in scenario.subjects.values():
        model = _subject_provider(spec.provider).create(
            scenario.execution_params(spec),
            seed=spec.params["seed"],
        )
        workload = _workload(scenario.workload.provider)
        prepared = workload.prepare(
            model, data, "predict", scenario.execution_params(scenario.workload)
        )
        try:
            module = model.backend_model
            assert str(next(module.parameters()).device) == scenario.device
            assert all(str(p.device) == scenario.device for p in module.parameters())
            assert all(str(b.device) == scenario.device for b in module.buffers())
        finally:
            workload.cleanup(prepared)
        del module, model, prepared

    scenario = scenario.model_copy(
        update={
            "measurement": MeasurementProfile(
                worker_groups=1,
                trials_per_worker=1,
                warmup_readonly=0,
                min_batch_seconds=1e-9,
                max_case_duration_seconds=300,
            )
        }
    )
    result = execute_scenario(scenario)
    assert result.status == "completed", result.model_dump()
    assert len(result.comparisons) == 2
    assert all(verdict.status == "pass" for verdict in result.comparisons)
    assert len(result.measurements) == 2
    assert all(
        m.status == "ok" and m.synchronization == "per_call"
        for m in result.measurements
    )
    assert all(
        phase.metadata["actual_device"] == scenario.device for phase in result.phases
    )
