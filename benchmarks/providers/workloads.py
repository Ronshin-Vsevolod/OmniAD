"""Batch and prequential detection workloads over train/test partitions.

Define phase setup, public model calls and observation identifiers. Fit
verification uses held-out predictions; streaming consumes test events in
order, predicting each event before updating the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from benchmarks.contracts import (
    DatasetBundle,
    PhaseCapabilities,
    ResultArtifact,
    UnsupportedExecutionError,
)
from benchmarks.providers.torch_diagnostics import inspect_module, precision_settings


@dataclass
class PreparedDetection:
    model: Any
    train: Any
    test: Any
    identities: tuple[int, ...]
    device: str = "cpu"


class BatchDetectionWorkload:
    """Fit and predict binary labels, including all model-owned preprocessing."""

    def prepare(
        self,
        subject: Any,
        data: DatasetBundle,
        phase: str,
        params: Mapping[str, Any],
    ) -> PreparedDetection:
        if phase not in {"fit", "predict"}:
            raise ValueError(f"Unsupported batch phase: {phase}")
        state = self._prepare(subject, data, params)
        if phase == "predict":
            subject.fit(state.train)
        return state

    def _prepare(
        self,
        subject: Any,
        data: DatasetBundle,
        params: Mapping[str, Any],
    ) -> PreparedDetection:
        train, test = data.splits["train"], data.splits["test"]
        # This built-in workload uses contiguous, globally indexed partitions.
        # The dataset provider must explicitly supply the start of the test split.
        start = data.metadata.properties["test_start"]
        # Require the exact built-in integer type, not bool or int subclasses.
        if type(start) is not int or start < 0:  # noqa: E721
            raise ValueError("test_start must be a non-negative integer")
        # An explicitly declared window predicts the last point of each
        # within-test window; no guessing an offset from the output length.
        window = params.get("window_size", 1)
        if (
            type(window) is not int  # noqa: E721
            or not 1 <= window <= min(len(train), len(test))
        ):
            raise ValueError("window_size must fit both dataset partitions")
        return PreparedDetection(
            model=subject,
            train=train,
            test=test,
            identities=tuple(range(start + window - 1, start + len(test))),
            device=self._device(params),
        )

    def _device(self, params: Mapping[str, Any]) -> str:
        """This CPU workload has no accelerator synchronization contract."""
        device = params.get("device", "cpu")
        if device != "cpu":
            raise UnsupportedExecutionError("BatchDetectionWorkload supports CPU only")
        return "cpu"

    def _labels(self, state: PreparedDetection, values: Any) -> ResultArtifact:
        return ResultArtifact(np.asarray(values), "binary_labels", state.identities)

    def _predict(self, state: PreparedDetection) -> ResultArtifact:
        return self._labels(state, state.model.predict(state.test))

    def execute(self, phase: str, prepared: PreparedDetection) -> ResultArtifact:
        if phase == "fit":
            prepared.model.fit(prepared.train)
            # No held-out prediction in the timed training phase.
            return ResultArtifact(None, "fitted_state")
        if phase == "predict":
            return self._predict(prepared)
        raise ValueError(f"Unsupported batch phase: {phase}")

    def output(self, outcome: ResultArtifact) -> ResultArtifact:
        return outcome

    def verification_output(
        self,
        phase: str,
        prepared: PreparedDetection,
        result: ResultArtifact,
    ) -> ResultArtifact:
        # Called only by the functional runner, before its cleanup.
        return self._predict(prepared) if phase == "fit" else result

    def cleanup(self, prepared: PreparedDetection) -> None:
        # The executor owns the lifetime; drop the model reference here.
        prepared.model = None


class TorchBatchDetectionWorkload(BatchDetectionWorkload):
    """PyTorch batch execution on the provider-selected CPU or CUDA device.

    The subject factory owns device availability and construction. This
    workload owns the synchronization declaration and functional evidence of
    actual placement using the fitted backend_model, already exposed by
    OmniAD's low-level API. The measurement engine only consumes the
    synchronization declaration.
    """

    def _device(self, params: Mapping[str, Any]) -> str:
        return str(params["device"])

    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        requires_sync = self._device(params).startswith("cuda:")
        return {
            phase: PhaseCapabilities(sync_required=requires_sync)
            for phase in ("fit", "predict")
        }

    def synchronize(self, prepared: PreparedDetection) -> None:
        if prepared.device.startswith("cuda:"):
            import torch

            torch.cuda.synchronize(prepared.device)

    def _placement(self, actual: str) -> dict[str, Any]:
        """Distinguish observed module placement from declared host boundaries."""
        return {
            "scope": "functional_verification",
            "hybrid_model": False,
            "components": {
                "public_input": {"device": "cpu", "evidence": "workload_contract"},
                "neural_model": {
                    "device": actual,
                    "evidence": "all_parameters_and_buffers",
                },
                "verification_labels": {
                    "device": "cpu",
                    "evidence": "numpy_result",
                },
            },
        }

    def verification_output(
        self,
        phase: str,
        prepared: PreparedDetection,
        result: ResultArtifact,
    ) -> ResultArtifact:
        evidence = super().verification_output(phase, prepared, result)
        observed = inspect_module(prepared.model.backend_model, prepared.device)
        self.synchronize(prepared)
        actual = observed["actual_device"]
        return replace(
            evidence,
            metadata={
                **evidence.metadata,
                "requested_device": prepared.device,
                "actual_device": actual,
                "device_scope": "neural model or representation",
                "placement": self._placement(actual),
                "precision": {
                    "parameter_dtypes": observed["parameter_dtypes"],
                    "buffer_dtypes": observed["buffer_dtypes"],
                    **precision_settings(prepared.device),
                },
            },
        )


class TorchEmbeddingDetectionWorkload(TorchBatchDetectionWorkload):
    """Neural text representation followed by a declared CPU detector.

    The built-in BERT scenarios use this workload for both devices. Only the
    fitted representation placement is verified by inspecting tensors;
    tokenization and the separate CPU detector are the pipeline contract,
    not individually profiled operations. Host transfers remain part of
    the public fit/predict operations.
    """

    def _placement(self, actual: str) -> dict[str, Any]:
        placement = super()._placement(actual)
        components = placement["components"]
        components["representation"] = components.pop("neural_model")
        components["tokenization"] = {
            "device": "cpu",
            "evidence": "workload_contract",
        }
        components["detector"] = {
            "device": "cpu",
            "evidence": "workload_contract",
        }
        placement["hybrid_model"] = actual != "cpu"
        return placement


class TorchReconstructionWorkload(TorchBatchDetectionWorkload):
    """Reconstruction inference has the existing read-only state guarantee.

    CPU and CUDA use the same operation and state policy; the inherited
    description determines synchronization from the configured device.
    """

    def _placement(self, actual: str) -> dict[str, Any]:
        placement = super()._placement(actual)
        placement["components"]["preprocessing"] = {
            "device": "cpu",
            "evidence": "workload_contract",
        }
        placement["components"]["threshold_calibration_and_labels"] = {
            "device": "cpu",
            "evidence": "workload_contract",
        }
        return placement

    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        capabilities = dict(super().describe(params))
        capabilities["predict"] = replace(capabilities["predict"], readonly=True)
        return capabilities


class StreamingDetectionWorkload(BatchDetectionWorkload):
    """Warm start, then predict-before-update for each ordered test event."""

    def prepare(
        self,
        subject: Any,
        data: DatasetBundle,
        phase: str,
        params: Mapping[str, Any],
    ) -> PreparedDetection:
        if phase != "stream":
            return super().prepare(subject, data, phase, params)
        if params.get("window_size", 1) != 1:
            raise ValueError("Streaming workload expects one label per event")
        state = self._prepare(subject, data, params)
        subject.fit(state.train)
        return state

    def execute(self, phase: str, prepared: PreparedDetection) -> ResultArtifact:
        if phase != "stream":
            return super().execute(phase, prepared)
        labels = []
        for row in prepared.test:
            labels.append(np.asarray(prepared.model.predict(row[None, :])).item())
            prepared.model.partial_fit(row)
        return self._labels(prepared, labels)
