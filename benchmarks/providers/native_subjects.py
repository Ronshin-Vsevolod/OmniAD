"""Assemble independent reference subjects from declared native components.

Unlike the model implementations in native/, this configuration glue uses
benchmark provider resolution and device policy. It never imports OmniAD.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchmarks.provider_loading import optional_dependency_boundary, resolve_symbol
from benchmarks.providers.device import cpu_device, model_options, torch_device
from benchmarks.providers.native.pipeline import NativeDetectionPipeline


def _construct(
    path: str,
    options: Mapping[str, Any],
    **execution_options: Any,
) -> Any:
    module = path.split(":", 1)[0]
    with optional_dependency_boundary(module):
        constructor = resolve_symbol(path)
        return constructor(**model_options(options), **execution_options)


def create_native_cpu(params: Mapping[str, Any], *, seed: int | None) -> Any:
    """Construct a CPU-only native detector from the configured constructor."""
    cpu_device(params)
    return _construct(
        params["constructor"],
        params["model_params"],
        random_state=seed,
    )


def create_native_torch(params: Mapping[str, Any], *, seed: int | None) -> Any:
    """Construct a native PyTorch detector on the explicitly requested device."""
    return _construct(
        params["constructor"],
        params["model_params"],
        random_state=seed,
        device=torch_device(params),
    )


def _embedding_pipeline(
    params: Mapping[str, Any],
    seed: int | None,
    **representation_options: Any,
) -> NativeDetectionPipeline:
    representation = params["representation"]
    detector = params["detector"]
    return NativeDetectionPipeline(
        representation=_construct(
            representation["constructor"],
            representation["params"],
            **representation_options,
        ),
        detector=_construct(
            detector["constructor"],
            detector["params"],
            random_state=seed,
        ),
    )


def create_cpu_embedding_pipeline(
    params: Mapping[str, Any],
    *,
    seed: int | None,
) -> NativeDetectionPipeline:
    """Compose a CPU representation and a CPU detector."""
    cpu_device(params)
    return _embedding_pipeline(params, seed)


def create_torch_embedding_pipeline(
    params: Mapping[str, Any],
    *,
    seed: int | None,
) -> NativeDetectionPipeline:
    """Compose a PyTorch representation and an independently chosen CPU detector."""
    return _embedding_pipeline(params, seed, device=torch_device(params))
