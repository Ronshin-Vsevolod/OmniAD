"""Low-level file I/O shared by the execution and reporting layers.

Integration
-----------
measurement.measure_phase() produces observations without knowing about
files. Its optional checkpoint callback is supplied by scenario_worker,
which builds a ScenarioExecution snapshot and writes it with atomic_json().
The controller in engine can recover that snapshot after a worker failure.

result_store uses the same atomic writers for the run manifest, resolved
configuration, environment and finalized scenario records. reporting uses
atomic_text() for derived CSV and Markdown files.

Provider metadata from contracts.DatasetMetadata, ResultArtifact and
ComparisonVerdict is filtered by diagnostic_metadata() in the worker
before it enters the JSON protocol. Model payloads stay in the worker.

This module owns serialization and safe file replacement, not benchmark
execution, result schemas or metric validation. Checkpoints omit fsync to
reduce interference with later trials; final artifacts sync before replacement.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def atomic_text(path: Path, content: str, *, sync: bool = True) -> None:
    """Replace a file atomically; optionally fsync its contents before replacement.

    Checkpoints can omit fsync to reduce interference with subsequent timing.
    Closing the file before replacement still protects against worker-process
    interruption, but does not guarantee survival of system or power failure.
    """
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            if sync:
                os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: Any, *, sync: bool = True) -> None:
    """Never silently convert NaN, infinity or arbitrary objects to JSON."""
    atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        sync=sync,
    )


def diagnostic_metadata(
    values: Mapping[str, Any], warnings: list[str], context: str
) -> dict[str, Any]:
    """Keep JSON-compatible diagnostics; explicitly flag omitted values."""
    result: dict[str, Any] = {}
    if not isinstance(values, Mapping):
        warnings.append(f"{context}: omitted metadata that is not a mapping")
        return result
    for key, value in values.items():
        if not isinstance(key, str):
            warnings.append(f"{context}: omitted non-string metadata key")
            continue
        try:
            result[key] = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError):
            warnings.append(f"{context}: omitted non-JSON metadata field {key!r}")
    return result
