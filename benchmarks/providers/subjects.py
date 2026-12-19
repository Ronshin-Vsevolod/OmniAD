"""Construct OmniAD subjects through its public factory.

The selected subject provider declares its execution backend. Device policy
is shared with native subject factories; no algorithm-name dispatch or
OmniAD parameter introspection is needed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchmarks.provider_loading import optional_dependency_boundary
from benchmarks.providers.device import cpu_device, model_options, torch_device
from omniad import get_detector
from omniad.core.base import BaseDetector


def _create(
    params: Mapping[str, Any],
    seed: int | None,
    **execution_options: Any,
) -> BaseDetector:
    options = model_options(params["model_params"])
    with optional_dependency_boundary():
        return get_detector(
            params["algorithm"],
            random_state=seed,
            **options,
            **execution_options,
        )


def create_omniad_cpu(params: Mapping[str, Any], *, seed: int | None) -> BaseDetector:
    """Create a CPU subject; no device keyword is passed to CPU-only algorithms."""
    cpu_device(params)
    return _create(params, seed)


def create_omniad_torch(
    params: Mapping[str, Any],
    *,
    seed: int | None,
) -> BaseDetector:
    """Create a device-aware PyTorch subject through get_detector()."""
    device = torch_device(params)
    return _create(params, seed, device=device)
