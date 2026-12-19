"""Independent sklearn components: numeric detector and text representation.

The detector owns score inversion and quantile calibration. TF-IDF owns the
vocabulary only; native.pipeline composes it with a configured detector.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer


class NativeIsolationForest:
    """Train IsolationForest and calibrate a quantile threshold."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        contamination: float = 0.1,
        n_jobs: int = -1,
        random_state: int | None = None,
        threshold_strategy: str = "quantile",
    ) -> None:
        if threshold_strategy != "quantile":
            raise ValueError("This baseline supports the quantile threshold only")
        self.contamination = contamination
        self.options = {
            "n_estimators": n_estimators,
            "n_jobs": n_jobs,
            "random_state": random_state,
        }
        self.model: Any = None
        self.threshold = 0.0

    def fit(self, X: Any) -> None:
        # The sklearn backend uses its default offset; both pipelines then
        # calibrate a separate quantile threshold on inverted decision scores.
        self.model = IsolationForest(**self.options)
        self.model.fit(X)
        self.threshold = float(
            np.quantile(self.predict_score(X), 1 - self.contamination)
        )

    def predict_score(self, X: Any) -> npt.NDArray[Any]:
        return cast(npt.NDArray[Any], -self.model.decision_function(X))

    def predict(self, X: Any) -> npt.NDArray[Any]:
        return (self.predict_score(X) > self.threshold).astype(int)


class NativeTfidfEmbedding:
    """Fit a vocabulary on training text and transform texts with that vocabulary."""

    def __init__(
        self,
        *,
        max_features: int = 1000,
        ngram_range: tuple[int, int] = (1, 1),
    ) -> None:
        self.max_features = max_features
        self.ngram_range = tuple(ngram_range)
        self.vectorizer: Any = None

    def fit_transform(self, texts: list[str]) -> Any:
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
        )
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts: list[str]) -> Any:
        return self.vectorizer.transform(texts)
