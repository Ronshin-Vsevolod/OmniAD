from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def get_tabular_data(
    n_samples: int = 5000,
    n_features: int = 20,
    contamination: float = 0.05,
    seed: int = 42,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """
    Generate tabular data with Gaussian normal + uniform anomalies.

    Returns
    -------
    X : npt.NDArray[Any] of shape (n_samples, n_features)
    y : npt.NDArray[Any] of shape (n_samples,), 0=normal, 1=anomaly
    """
    rng = np.random.default_rng(seed)

    n_anomalies = max(1, int(n_samples * contamination))
    n_normal = n_samples - n_anomalies

    X_normal = rng.standard_normal((n_normal, n_features))
    X_anomalies = rng.uniform(low=-6, high=6, size=(n_anomalies, n_features))

    X = np.vstack([X_normal, X_anomalies]).astype(np.float32)
    y = np.concatenate([np.zeros(n_normal), np.ones(n_anomalies)])

    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def get_timeseries_data(
    n_samples: int = 2000,
    n_features: int = 3,
    contamination: float = 0.05,
    seed: int = 42,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """
    Generate multivariate time-series with injected point anomalies.

    Returns
    -------
    X : npt.NDArray[Any] of shape (n_samples, n_features)
    y : npt.NDArray[Any] of shape (n_samples,), 0=normal, 1=anomaly
    """
    rng = np.random.default_rng(seed)

    t = np.linspace(0, 8 * np.pi, n_samples)
    channels = []
    for i in range(n_features):
        freq = 1.0 + i * 0.3
        phase = i * np.pi / n_features
        signal = np.sin(freq * t + phase) + rng.normal(0, 0.05, n_samples)
        channels.append(signal)

    X = np.column_stack(channels).astype(np.float32)
    y = np.zeros(n_samples)

    n_anomalies = max(1, int(n_samples * contamination))
    anomaly_idx = rng.choice(n_samples, size=n_anomalies, replace=False)
    X[anomaly_idx] += rng.uniform(3, 6, size=(n_anomalies, n_features))
    y[anomaly_idx] = 1

    return X, y


def get_text_data(
    n_samples: int = 200,
    contamination: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], npt.NDArray[Any]]:
    """
    Generate synthetic log-like text data with anomalous entries.

    Returns
    -------
    texts : list[str] of length n_samples
    y : npt.NDArray[Any] of shape (n_samples,), 0=normal, 1=anomaly
    """
    rng = np.random.default_rng(seed)

    normal_templates = [
        "user {user} login successful from {ip}",
        "session {sid} started for user {user}",
        "file {fname} opened by user {user}",
        "connection established to {host}:{port}",
        "backup completed successfully in {dur}s",
        "user {user} logout session {sid}",
        "health check passed for service {svc}",
        "request processed in {dur}ms status 200",
        "cache hit ratio {ratio}% for service {svc}",
        "database query completed in {dur}ms",
    ]

    anomaly_templates = [
        "CRITICAL kernel panic segfault at {addr}",
        "FATAL out of memory oom killer activated pid {pid}",
        "ERROR disk full write failed on {mount}",
        "ALERT unauthorized access attempt from {ip}",
        "CRITICAL database connection pool exhausted",
        "FATAL segmentation fault in module {mod} core dumped",
        "ERROR SSL certificate expired for {host}",
        "CRITICAL memory corruption detected at {addr}",
    ]

    n_anomalies = max(1, int(n_samples * contamination))
    n_normal = n_samples - n_anomalies

    texts = []
    for _ in range(n_normal):
        tmpl = normal_templates[rng.integers(len(normal_templates))]
        text = tmpl.format(
            user=f"user{rng.integers(100)}",
            ip=f"192.168.{rng.integers(256)}.{rng.integers(256)}",
            sid=f"sess{rng.integers(10000)}",
            fname=f"file{rng.integers(1000)}.log",
            host=f"srv{rng.integers(50)}",
            port=rng.integers(1024, 65535),
            dur=rng.integers(1, 5000),
            svc=f"svc{rng.integers(20)}",
            ratio=rng.integers(50, 100),
        )
        texts.append(text)

    for _ in range(n_anomalies):
        tmpl = anomaly_templates[rng.integers(len(anomaly_templates))]
        text = tmpl.format(
            addr=f"0x{rng.integers(0xFFFFFF):06x}",
            pid=rng.integers(1000, 50000),
            mount=f"/dev/sd{chr(ord('a') + rng.integers(8))}",
            ip=f"10.{rng.integers(256)}.{rng.integers(256)}.{rng.integers(256)}",
            mod=f"mod{rng.integers(100)}",
            host=f"ext{rng.integers(50)}.example.com",
        )
        texts.append(text)

    y = np.concatenate([np.zeros(n_normal), np.ones(n_anomalies)])

    idx = rng.permutation(n_samples)
    texts = [texts[i] for i in idx]
    y = y[idx]

    return texts, y


def get_cv_data(
    n_samples: int = 50,
    channels: int = 3,
    height: int = 64,
    width: int = 64,
    contamination: float = 0.1,
    seed: int = 42,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """
    Generate synthetic image data with anomalous patches.

    Returns
    -------
    X : npt.NDArray[Any] of shape (n_samples, channels, height, width), float32
    y : npt.NDArray[Any] of shape (n_samples,), 0=normal, 1=anomaly
    """
    rng = np.random.default_rng(seed)

    n_anomalies = max(1, int(n_samples * contamination))
    n_normal = n_samples - n_anomalies

    # Normal: smooth gradient + noise
    X_normal = np.zeros((n_normal, channels, height, width), dtype=np.float32)
    for i in range(n_normal):
        for c in range(channels):
            grad = np.linspace(0.2, 0.8, width)
            X_normal[i, c] = grad[None, :] + rng.normal(0, 0.05, (height, width))

    # Anomalies: same base + bright patch
    X_anom = np.zeros((n_anomalies, channels, height, width), dtype=np.float32)
    for i in range(n_anomalies):
        for c in range(channels):
            grad = np.linspace(0.2, 0.8, width)
            X_anom[i, c] = grad[None, :] + rng.normal(0, 0.05, (height, width))
        # Inject bright patch
        ph = rng.integers(8, 20)
        pw = rng.integers(8, 20)
        py = rng.integers(0, height - ph)
        px = rng.integers(0, width - pw)
        X_anom[i, :, py : py + ph, px : px + pw] = rng.uniform(0.8, 1.0)

    X = np.clip(np.vstack([X_normal, X_anom]), 0, 1).astype(np.float32)
    y = np.concatenate([np.zeros(n_normal), np.ones(n_anomalies)])

    idx = rng.permutation(n_samples)
    return X[idx], y[idx]
