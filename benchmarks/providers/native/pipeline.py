"""Independent composition of representation and anomaly detection.

The factory outside this package supplies the two components. No OmniAD
adapter, detector registry or threshold implementation is used here.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy.typing as npt


class Representation(Protocol):
    def fit_transform(self, X: Any) -> Any:
        ...

    def transform(self, X: Any) -> Any:
        ...


class Detector(Protocol):
    def fit(self, X: Any) -> Any:
        ...

    def predict_score(self, X: Any) -> npt.NDArray[Any]:
        ...

    def predict(self, X: Any) -> npt.NDArray[Any]:
        ...


class NativeDetectionPipeline:
    """Apply a fitted representation and a separately supplied detector."""

    def __init__(self, representation: Representation, detector: Detector) -> None:
        self.representation = representation
        self.detector = detector

    @property
    def backend_model(self) -> Any:
        """Expose the neural representation when provided by the encoder."""
        return getattr(self.representation, "backend_model", None)

    def fit(self, X: Any) -> None:
        self.detector.fit(self.representation.fit_transform(X))

    def predict_score(self, X: Any) -> npt.NDArray[Any]:
        return self.detector.predict_score(self.representation.transform(X))

    def predict(self, X: Any) -> npt.NDArray[Any]:
        return self.detector.predict(self.representation.transform(X))
