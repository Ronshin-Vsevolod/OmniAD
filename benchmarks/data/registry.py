"""
Dataset registry for benchmarks.

Central place to register all data loaders (real + synthetic).
Delegates synthetic generation to ``benchmarks.data.synthetic``.
"""
from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .synthetic import (
    get_cv_data,
    get_tabular_data,
    get_text_data,
    get_timeseries_data,
)

DATA_DIR = Path(__file__).parent / "files"


def _load_npz(
    domain: str, name: str
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Load a preprocessed dataset from a compressed ``.npz`` file.

    Parameters
    ----------
    domain : str
        Data domain (e.g., ``'tabular'``, ``'timeseries'``).
    name : str
        Dataset identifier.

    Returns
    -------
    X : npt.NDArray[np.float32]
        Feature matrix or sequence.
    y : npt.NDArray[np.float32]
        Binary anomaly labels (``1.0`` = anomaly, ``0.0`` = normal).
    """
    path = DATA_DIR / domain / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset '{name}' not found at {path}. "
            f"Run `python benchmarks/prepare_datasets.py` first."
        )
    data = np.load(path)
    return data["X"].astype(np.float32), data["y"].astype(np.float32)


DATA_LOADERS: dict[str, dict[str, Callable[..., tuple[Any, npt.NDArray[Any]]]]] = {
    "tabular": {
        "thyroid": lambda: _load_npz("tabular", "thyroid"),
        "shuttle": lambda: _load_npz("tabular", "shuttle"),
        "synthetic": get_tabular_data,
    },
    "timeseries": {
        "nab_ec2": lambda: _load_npz("timeseries", "nab_ec2"),
        "synthetic": get_timeseries_data,
    },
    "text": {
        "synthetic": get_text_data,
    },
    "cv": {
        "mnist_anomaly": lambda: _load_npz("cv", "mnist_anomaly"),
        "synthetic": get_cv_data,
    },
}


def load_data(
    domain: str,
    dataset: str,
    **kwargs: Any,
) -> tuple[Any, npt.NDArray[Any]]:
    """
    Load a dataset by domain and name.

    Extra ``**kwargs`` are forwarded to the underlying loader only if
    the loader's signature accepts them (inspected at call time), so
    callers can safely pass ``n_features`` even for domains that
    don't use it.

    Parameters
    ----------
    domain : str
        Data domain (tabular, timeseries, text, cv).
    dataset : str
        Dataset name (synthetic, thyroid, etc.).
    **kwargs
        Forwarded to the loader (e.g., n_samples, n_features).

    Returns
    -------
    X : array-like
    y : npt.NDArray[Any] of {0, 1}
    """
    if domain not in DATA_LOADERS:
        available = ", ".join(DATA_LOADERS.keys())
        raise ValueError(f"Unknown domain: '{domain}'. Available: {available}")

    if dataset not in DATA_LOADERS[domain]:
        available = ", ".join(DATA_LOADERS[domain].keys())
        raise ValueError(
            f"Unknown dataset: '{dataset}' for domain '{domain}'. "
            f"Available: {available}"
        )

    loader = DATA_LOADERS[domain][dataset]

    if kwargs:
        try:
            sig = inspect.signature(loader)
            accepted = set(sig.parameters.keys())
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        except (ValueError, TypeError):
            pass

    return loader(**kwargs)
