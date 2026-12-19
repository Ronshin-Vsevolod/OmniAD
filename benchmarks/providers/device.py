"""Execution-device policy for the built-in subject factories.

Scenario supplies the shared requested device. This module interprets it
for the supported backends; the measurement engine never interprets device
names or probes hardware. Native model implementations do not import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchmarks.contracts import UnsupportedExecutionError
from benchmarks.provider_loading import optional_dependency_boundary


def cpu_device(params: Mapping[str, Any]) -> None:
    """Accept only CPU for factories that cannot select another device."""
    device = params.get("device", "cpu")
    if device != "cpu":
        raise UnsupportedExecutionError(f"This provider supports CPU, not {device!r}")


def torch_device(params: Mapping[str, Any]) -> str:
    """Resolve an explicit CPU or indexed CUDA request without fallback."""
    with optional_dependency_boundary():
        import torch

    requested = params.get("device")
    if not isinstance(requested, str):
        raise ValueError("A PyTorch benchmark requires an explicit scenario device")
    device = torch.device(requested)
    if str(device) != requested:
        raise ValueError("Use the canonical device spelling")
    if device.type == "cpu" and device.index is None:
        return "cpu"
    if device.type != "cuda" or device.index is None:
        raise UnsupportedExecutionError("Use cpu or an explicit cuda:<index> device")
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise UnsupportedExecutionError(f"CUDA device {device} is unavailable")
    return str(device)


def model_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Copy constructor options; the factory supplies seed and device."""
    if "device" in options or "random_state" in options:
        raise ValueError("Declare device at scenario level and seed in subject params")
    return dict(options)
