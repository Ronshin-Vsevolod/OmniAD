from __future__ import annotations

import logging
import os
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from sklearn.feature_extraction.text import TfidfVectorizer

from omniad.core.adapters.composition_adapter import BaseCompositionAdapter
from omniad.core.adapters.representation_adapter import BaseRepresentationAdapter
from omniad.core.exceptions import ConfigError
from omniad.utils.detectors import build_detector, get_available_detectors
from omniad.utils.introspection import (
    resolve_default_inner_detector,
    resolve_delegated_capabilities,
    resolve_delegated_capabilities_dict,
)

logger = logging.getLogger(__name__)


class TfidfDetectorAdapter(BaseRepresentationAdapter, BaseCompositionAdapter):
    """
    Text anomaly detector using TF-IDF vectorization.

    Converts raw text to TF-IDF vectors, then fits a configurable
    OmniAD tabular detector on the resulting feature matrix.

    Parameters
    ----------
    detector : str, default="IsolationForest"
        Backend anomaly detector. Supported: "IsolationForest", "LOF", "OCSVM".
    max_features : int, default=1000
        Maximum number of TF-IDF features (vocabulary size).
    ngram_range : tuple[int, int], default=(1, 1)
        Range of n-grams for TF-IDF. (1, 2) includes bigrams.
    contamination : float, default=0.1
        Expected proportion of anomalies.
    random_state : int or None, default=None
        Random seed for reproducibility.
    detector_kwargs : dict or None, default=None
        Additional parameters passed directly to the detector constructor.
        Example: {"n_estimators": 200} for IForest,
                 {"n_neighbors": 20} for LOF.

    Examples
    --------
    >>> from omniad import get_detector
    >>> logs = ["User login", "User logout", "KERNEL PANIC segfault"]
    >>> model = get_detector("TfidfDetector", contamination=0.1)
    >>> model.fit(logs)

    >>> model = get_detector(
    ...     "TfidfDetector",
    ...     detector="LOF",
    ...     detector_kwargs={"n_neighbors": 10},
    ... )
    """

    _serialization_exclude = frozenset({"_vectorizer"})

    def __init__(
        self,
        detector: str = "IsolationForest",
        max_features: int = 1000,
        ngram_range: tuple[int, int] = (1, 1),
        contamination: float = 0.1,
        random_state: int | None = None,
        detector_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.detector = detector
        self._detector: Any = None
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.random_state = random_state
        self.detector_kwargs = detector_kwargs or {}

        if detector not in get_available_detectors():
            raise ConfigError(
                f"Unknown detector '{detector}'."
                f"Available: {get_available_detectors()}"
            )

        super().__init__(contamination=contamination, **kwargs)

    @classmethod
    def get_validation_rules(cls) -> set[str]:
        return {"domain_text"}

    def _fit_representation(self, X: Any) -> Any:
        """Fit the vocabulary and return the sparse training representation."""
        logger.debug(
            "Vectorizer: max_features=%d, ngram_range=%s",
            self.max_features,
            self.ngram_range,
        )
        logger.debug("Detector: %s", self.detector)

        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
        )
        return self._vectorizer.fit_transform(X)

    def _transform_representation(self, X: Any) -> Any:
        """Transform validated text with the fitted vocabulary."""
        return self._vectorizer.transform(X)

    def _fit_on_representation(self, Z: Any, y: Any | None = None) -> None:
        """Fit the inner detector on the sparse representation."""
        self._detector = build_detector(
            name=self.detector,
            caller="TfidfDetector",
            contamination=self.contamination,
            random_state=self.random_state,
            **(self.detector_kwargs or {}),
        )
        self._detector.fit(Z)
        self._backend_model = self._detector.backend_model

    def _score_representation(self, Z: Any) -> npt.NDArray[Any]:
        """Delegate scoring to the fitted inner detector."""
        return cast(npt.NDArray[Any], self._detector.predict_score(Z))

    def _save_backend(self, path: str) -> None:
        import joblib

        joblib.dump(self._vectorizer, os.path.join(path, "vectorizer.joblib"))
        self._detector.save(os.path.join(path, "detector.zip"))

    def _load_backend(self, path: str) -> None:
        import joblib

        self._vectorizer = joblib.load(os.path.join(path, "vectorizer.joblib"))
        self._detector = build_detector(
            name=self.detector,
            caller="TfidfDetector",
            contamination=self.contamination,
            random_state=self.random_state,
            **(self.detector_kwargs or {}),
        )
        self._detector.load(os.path.join(path, "detector.zip"))
        self._backend_model = self._detector.backend_model

    def _to_vectors(self, X: Any) -> Any:
        """Validate raw text and return its embedding for delegated calls."""
        X = self._validate(X)
        vectors = self._transform_representation(X)
        return np.asarray(vectors.todense())

    @classmethod
    def get_capabilities(cls) -> set[str]:
        """Class-level default: capabilities of the default `detector=`."""
        return resolve_delegated_capabilities(resolve_default_inner_detector(cls))

    @property
    def capabilities(self) -> dict[str, bool]:
        """Delegatable capabilities of the actually configured `detector=`."""
        return resolve_delegated_capabilities_dict(self.detector)
