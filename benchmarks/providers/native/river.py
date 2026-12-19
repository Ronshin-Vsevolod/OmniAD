"""HalfSpaceTrees with a score-before-learn EWMA threshold.

Warm-start scores initialize the mean and variance. Each incremental update
scores the incoming event before updating the trees and threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from river.anomaly import HalfSpaceTrees


class NativeHalfSpaceTrees:
    def __init__(
        self,
        *,
        n_trees: int = 25,
        window_size: int = 250,
        contamination: float = 0.1,
        random_state: int | None = None,
        threshold_strategy: str = "ewma",
    ) -> None:
        if threshold_strategy != "ewma":
            raise ValueError("This baseline supports the EWMA threshold only")
        # EWMA uses alpha and k, not contamination.
        self.n_trees = n_trees
        self.window_size = window_size
        self.seed = random_state
        self.model: Any = None
        self.mean = 0.0
        self.variance = 0.0

    @staticmethod
    def _features(row: npt.NDArray[Any]) -> dict[int, float]:
        return {i: float(value) for i, value in enumerate(row)}

    @property
    def threshold(self) -> float:
        return float(self.mean + 3.0 * self.variance**0.5)

    def fit(self, X: npt.NDArray[Any]) -> None:
        self.model = HalfSpaceTrees(
            n_trees=self.n_trees,
            window_size=self.window_size,
            seed=self.seed,
        )
        scores = np.empty(len(X))
        for i, row in enumerate(X):
            features = self._features(row)
            scores[i] = self.model.score_one(features)
            self.model.learn_one(features)
        self.mean = float(scores.mean())
        self.variance = float(scores.var())

    def predict_score(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return np.array([self.model.score_one(self._features(row)) for row in X])

    def predict(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return (self.predict_score(X) > self.threshold).astype(int)

    def partial_fit(self, row: npt.NDArray[Any]) -> None:
        features = self._features(row)
        score = float(self.model.score_one(features))
        self.model.learn_one(features)
        delta = score - self.mean
        self.mean += 0.05 * delta
        self.variance = 0.95 * (self.variance + 0.05 * delta**2)
