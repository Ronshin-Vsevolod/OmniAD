"""
Layer 1.5 template for detectors operating on an intermediate representation.

BaseDetector owns public validation, threshold calibration, serialization and
the lifetime of the training-score cache. This template owns the sequence of
representation preparation, detector fitting and scoring on that representation.
BaseTransformersAdapter and TfidfDetectorAdapter provide the actual transforms.
BaseCompositionAdapter is independent: a nested OmniAD detector is optional.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy.typing as npt

from omniad.core.base import BaseDetector
from omniad.utils.errors import backend_boundary


class BaseRepresentationAdapter(BaseDetector):
    """Train a detection component on a separately prepared representation.

    The representation remains valid after fitting the detection component.
    Training and calibration reuse it without copying or transforming it again.
    Jointly trained encoders do not use this template.
    """

    def _fit_backend(self, X: Any, y: Any | None = None) -> None:
        Z = self._fit_representation(X)
        self._fit_on_representation(Z, y)

        if self._requires_training_scores() and self._cached_train_scores is None:
            with backend_boundary(self.__class__.__name__, phase="predict_score"):
                self._cached_train_scores = self._score_representation(Z)

    def _predict_score_backend(self, X: Any) -> npt.NDArray[Any]:
        Z = self._transform_representation(X)
        return self._score_representation(Z)

    @abstractmethod
    def _fit_representation(self, X: Any) -> Any:
        """Prepare the representation producer and transform validated training X."""

    @abstractmethod
    def _transform_representation(self, X: Any) -> Any:
        """Transform validated X using the fitted representation producer."""

    @abstractmethod
    def _fit_on_representation(self, Z: Any, y: Any | None = None) -> None:
        """Fit the detection component without changing the values of Z.

        Do not change the representation producer. If a backend needs to
        modify the input values in place, its adapter must isolate that work.
        """

    @abstractmethod
    def _score_representation(self, Z: Any) -> npt.NDArray[Any]:
        """Return post-fit anomaly scores without modifying Z or training.

        Higher values indicate larger anomalies, as required by BaseDetector.
        """
