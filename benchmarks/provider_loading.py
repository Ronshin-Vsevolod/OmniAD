"""Resolve trusted provider paths shared by worker and composition factories.

Object resolution and missing-dependency classification live here. Construction
and protocol validation remain with callers. No model dependencies are imported.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from benchmarks.contracts import UnsupportedExecutionError


def resolve_symbol(path: str) -> Any:
    module_name, attributes = path.split(":", 1)
    value: Any = importlib.import_module(module_name)
    for attribute in attributes.split("."):
        value = getattr(value, attribute)
    return value


@contextmanager
def optional_dependency_boundary(
    provider_module: str | None = None,
) -> Iterator[None]:
    """Distinguish missing dependencies from missing project/provider modules.

    Only the provider's import or construction boundary uses this conversion;
    exceptions from execution itself remain failures.
    """
    try:
        yield
    except ModuleNotFoundError as exc:
        missing = exc.name
        if (
            not missing
            or missing.split(".")[0] in {"benchmarks", "omniad"}
            or (
                provider_module is not None
                and (
                    provider_module == missing
                    or provider_module.startswith(missing + ".")
                )
            )
        ):
            raise
        raise UnsupportedExecutionError(f"Missing dependency: {missing}") from exc
