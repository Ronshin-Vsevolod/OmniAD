"""PyTorch-only functional execution diagnostics for built-in workloads.

Torch workloads call these helpers after a separate functional operation, not
from the measurement loop. They verify model placement and record observable
precision settings without changing model or process configuration. These
observations are not a kernel trace or proof of the dtype of every operation.
"""

from __future__ import annotations

import os
from typing import Any


def inspect_module(module: Any, requested: str) -> dict[str, Any]:
    """Require all registered parameters and buffers on the requested device."""
    parameters = list(module.named_parameters())
    buffers = list(module.named_buffers())
    if not parameters:
        raise RuntimeError("Cannot verify device: fitted module has no parameters")

    for kind, tensors in (("parameter", parameters), ("buffer", buffers)):
        for name, tensor in tensors:
            actual = str(tensor.device)
            if actual != requested:
                raise RuntimeError(
                    f"Requested device {requested!r}, observed {actual!r} "
                    f"in {kind} {name!r}"
                )

    return {
        "actual_device": str(parameters[0][1].device),
        "parameter_dtypes": sorted({str(t.dtype) for _, t in parameters}),
        "buffer_dtypes": sorted({str(t.dtype) for _, t in buffers}),
    }


def _read_setting(
    root: Any,
    path: str,
    unavailable: dict[str, str],
) -> Any:
    """Read an optional version-dependent backend flag, preserving absence."""
    value = root
    try:
        for part in path.split("."):
            value = getattr(value, part)
    except (AttributeError, RuntimeError) as exc:
        unavailable[path] = str(exc)
        return None
    return value


def precision_settings(device: str) -> dict[str, Any]:
    """Observe ambient precision policy in the current functional worker.

    Float32 tensor storage does not establish float32 kernel arithmetic.
    PyTorch versions expose different TF32 APIs; record both available
    families rather than assuming that defaults or a single flag suffice.
    Autocast is the ambient state at verification, not a trace inside fit()
    or predict(). No precision or determinism settings are changed.
    """
    import torch

    device_type = device.split(":", 1)[0]
    try:
        autocast = torch.is_autocast_enabled(device_type)
    except TypeError:  # Older PyTorch 2.x APIs.
        autocast = (
            torch.is_autocast_enabled()
            if device_type == "cuda"
            else torch.is_autocast_cpu_enabled()
        )

    try:
        autocast_dtype = torch.get_autocast_dtype(device_type)
    except AttributeError:  # Older PyTorch 2.x APIs.
        autocast_dtype = (
            torch.get_autocast_gpu_dtype()
            if device_type == "cuda"
            else torch.get_autocast_cpu_dtype()
        )

    unavailable: dict[str, str] = {}
    try:
        matmul_precision = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        # Some precision APIs are incompatible with alternative policy APIs.
        # Preserve the read failure rather than inventing a precision value.
        matmul_precision = None
        unavailable["get_float32_matmul_precision"] = str(exc)

    result: dict[str, Any] = {
        "scope": "ambient_at_functional_verification",
        "default_dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": matmul_precision,
        "autocast_enabled": autocast,
        "autocast_dtype": str(autocast_dtype),
    }
    if device_type == "cuda":
        paths = (
            "backends.fp32_precision",
            "backends.cuda.matmul.fp32_precision",
            "backends.cudnn.fp32_precision",
            "backends.cudnn.conv.fp32_precision",
            "backends.cudnn.rnn.fp32_precision",
            "backends.cuda.matmul.allow_tf32",
            "backends.cudnn.allow_tf32",
            "backends.cuda.matmul.allow_fp16_reduced_precision_reduction",
            "backends.cuda.matmul.allow_bf16_reduced_precision_reduction",
            "backends.cuda.matmul.allow_fp16_accumulation",
        )
        result["cuda_backend_settings"] = {
            path: _read_setting(torch, path, unavailable) for path in paths
        }
        result["tf32_environment"] = {
            name: os.environ.get(name)
            for name in (
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            )
        }
    if unavailable:
        result["unavailable_settings"] = unavailable
    return result
