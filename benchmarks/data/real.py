"""
Real dataset loaders.
Reads pre-processed .npz files from benchmarks/data/files/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

_DATA_DIR = Path(__file__).parent / "files"

REAL_DATASETS: dict[str, dict[str, str]] = {
    "tabular": {
        "thyroid": "Thyroid (ODDS via OpenML), 3772 samples, 6 features",
        "shuttle": "Shuttle (ODDS via OpenML), 49097 samples, 9 features",
    },
    "timeseries": {
        "nab_ec2": "NAB EC2 CPU utilization, ~4000 points",
    },
    "cv": {
        "mnist_anomaly": "MNIST digit anomaly (0 vs 9), 1100 images 28x28",
    },
}


def load_real_dataset(
    domain: str,
    name: str,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """
    Load a pre-processed real-world dataset.

    Parameters
    ----------
    domain : str
        Data domain (tabular, timeseries, cv).
    name : str
        Dataset name.

    Returns
    -------
    X : np.ndarray
    y : np.ndarray of {0.0, 1.0}
    """
    path = _DATA_DIR / domain / f"{name}.npz"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset '{domain}/{name}' not found at {path}.\n"
            f"Run: python benchmarks/prepare_datasets.py"
        )

    data = np.load(str(path))
    return data["X"].astype(np.float32), data["y"].astype(np.float32).ravel()


def get_available_real_datasets() -> dict[str, list[str]]:
    """Return available real datasets by domain."""
    result: dict[str, list[str]] = {}
    for domain, datasets in REAL_DATASETS.items():
        available = []
        for name in datasets:
            path = _DATA_DIR / domain / f"{name}.npz"
            if path.exists():
                available.append(name)
        result[domain] = available
    return result
