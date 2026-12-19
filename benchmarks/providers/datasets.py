"""Synthetic dataset providers with deterministic splits and provenance.

The stream provider maps generated feature values to a fixed [0, 1] range.
All other providers preserve the generator's observation representation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from benchmarks.contracts import DatasetBundle, DatasetMetadata
from benchmarks.data.synthetic import (
    get_cv_data,
    get_tabular_data,
    get_text_data,
    get_timeseries_data,
)

Generator = Callable[..., tuple[Any, npt.NDArray[Any]]]


def _fingerprint(X: Any, y: npt.NDArray[Any]) -> str:
    digest = hashlib.sha256()
    if isinstance(X, np.ndarray):
        digest.update(str(X.shape).encode())
        digest.update(X.dtype.str.encode())
        digest.update(X.tobytes())
    else:
        digest.update(json.dumps(X, ensure_ascii=False).encode())
    digest.update(y.dtype.str.encode())
    digest.update(y.tobytes())
    return digest.hexdigest()


def _load(
    params: Mapping[str, Any],
    generator: Generator,
    *,
    domain: str,
    semantics: str,
    ordered: bool = False,
    bounded: bool = False,
    train_usage: str = "Unsupervised fit on train only; no test labels used",
) -> DatasetBundle:
    options = dict(params)
    fraction = options.pop("train_fraction", 0.7)
    if not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError("train_fraction must be strictly between zero and one")
    options.setdefault("seed", 42)
    X, y = generator(**options)
    if bounded:
        # Fixed, shared input convention for River's [0, 1] feature limits.
        X = np.clip((X + 6.0) / 12.0, 0.0, 1.0).astype(np.float32)
    cut = int(len(X) * fraction)
    if not 0 < cut < len(X):
        raise ValueError("Dataset must have nonempty train and test partitions")
    fingerprint = _fingerprint(X, y)
    return DatasetBundle(
        splits={"train": X[:cut], "test": X[cut:]},
        targets={"test": y[cut:]},
        metadata=DatasetMetadata(
            dataset_id=f"synthetic-{domain}",
            source=f"benchmarks.data.synthetic:{generator.__name__}",
            version=f"sha256:{fingerprint}",
            split_protocol=(
                "chronological/generated event order; contiguous holdout"
                if ordered
                else "generator-shuffled order; contiguous holdout"
            ),
            data_semantics=semantics,
            label_protocol="Synthetic injected anomalies; 1=anomaly, 0=normal",
            train_usage=train_usage,
            domain=domain,
            properties={
                "generator_params": options,
                "train_fraction": fraction,
                "train_count": cut,
                "test_count": len(X) - cut,
                "test_start": cut,
                "input_transform": "clip((x+6)/12,0,1)" if bounded else "none",
            },
        ),
    )


def load_tabular(params: Mapping[str, Any]) -> DatasetBundle:
    return _load(params, get_tabular_data, domain="tabular", semantics="feature row")


def load_text(params: Mapping[str, Any]) -> DatasetBundle:
    return _load(params, get_text_data, domain="text", semantics="raw log text")


def load_timeseries(params: Mapping[str, Any]) -> DatasetBundle:
    return _load(
        params,
        get_timeseries_data,
        domain="timeseries",
        semantics="time step",
        ordered=True,
    )


def load_images(params: Mapping[str, Any]) -> DatasetBundle:
    return _load(params, get_cv_data, domain="cv", semantics="CHW image")


def load_stream(params: Mapping[str, Any]) -> DatasetBundle:
    return _load(
        params,
        get_tabular_data,
        domain="stream",
        semantics="feature event",
        ordered=True,
        bounded=True,
        train_usage=(
            "Unsupervised warm start on train; stream phase updates on each "
            "test event only after predicting it; no test labels used"
        ),
    )
