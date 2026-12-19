"""
Layer 1.5 tests for representation-based fitting and calibration.

The template is tested independently of transformers and inner OmniAD detectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import sparse

from omniad.core.adapters.representation_adapter import BaseRepresentationAdapter
from omniad.core.exceptions import BackendError
from omniad.utils.thresholds import resolve_threshold


class _RepresentationDetector(BaseRepresentationAdapter):
    """A detector scoring distance to the training mean."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fit_calls = 0
        self.transform_calls = 0
        self.score_calls = 0

    def _fit_representation(self, X):
        self.fit_calls += 1
        return X * 2

    def _transform_representation(self, X):
        self.transform_calls += 1
        return X * 2

    def _fit_on_representation(self, Z, y=None):
        self.training_representation = Z
        self.center = float(Z.mean())

    def _score_representation(self, Z):
        self.score_calls += 1
        self.scored_representation = Z
        values = Z.toarray() if sparse.issparse(Z) else Z
        return np.abs(values[:, 0] - self.center)

    def _save_backend(self, path):
        pass

    def _load_backend(self, path):
        pass

    @classmethod
    def get_validation_rules(cls):
        return super().get_validation_rules() - {"reject_sparse"}


@pytest.mark.parametrize("strategy", [None, 0.5, "quantile", "sigma3", "ewma"])
@pytest.mark.parametrize("as_sparse", [False, True])
def test_fit_reuses_training_representation(strategy, as_sparse) -> None:
    model = _RepresentationDetector(threshold_strategy=strategy)
    X = np.array([[1.0], [4.0], [8.0]])
    train = sparse.csr_matrix(X) if as_sparse else X
    model.fit(train)

    expected = np.abs(X[:, 0] * 2 - 26 / 3)
    assert model.fit_calls == 1
    assert model.transform_calls == 0
    assert model.score_calls == int(isinstance(strategy, str))
    if isinstance(strategy, str):
        assert model.scored_representation is model.training_representation
        assert model.threshold_ == pytest.approx(
            resolve_threshold(strategy).fit(expected, model.contamination)
        )
    else:
        assert model.threshold_ == strategy
    assert model._cached_train_scores is None

    np.testing.assert_allclose(model.predict_score(train), expected)
    assert model.transform_calls == 1
    assert model.scored_representation is not model.training_representation

    new_train = np.array([[2.0], [5.0]])
    model.fit(sparse.csr_matrix(new_train) if as_sparse else new_train)
    assert model.fit_calls == 2
    assert model.transform_calls == 1
    if isinstance(strategy, str):
        assert model.threshold_ == pytest.approx(
            resolve_threshold(strategy).fit(np.array([3.0, 3.0]), model.contamination)
        )
    assert model._cached_train_scores is None


def test_fit_calibration_scoring_failure_keeps_error_phase(monkeypatch) -> None:
    model = _RepresentationDetector()

    def fail(Z):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(model, "_score_representation", fail)
    with pytest.raises(BackendError, match="predict_score"):
        model.fit(np.array([[1.0], [4.0]]))
    assert model._cached_train_scores is None
