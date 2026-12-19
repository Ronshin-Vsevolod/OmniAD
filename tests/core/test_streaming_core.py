import numpy as np
import pytest

import omniad.core.base as base_module
from omniad.core.exceptions import BackendError, CapabilityError, DataFormatError
from omniad.utils.thresholds import EWMAThreshold, QuantileThreshold
from tests.doubles import DummyDetector, DummyStreamingDetector

X = np.random.default_rng(0).normal(size=(30, 4))


def test_partial_fit_requires_mixin() -> None:
    model = DummyDetector().fit(X)
    with pytest.raises(CapabilityError):
        model.partial_fit(X[0])


def test_partial_fit_requires_prior_fit() -> None:
    with pytest.raises(CapabilityError):
        DummyStreamingDetector().partial_fit(X[0])


def test_partial_fit_updates_threshold_with_streaming_strategy() -> None:
    model = DummyStreamingDetector(threshold_strategy="ewma").fit(X)
    before = model.threshold_
    for row in X[:10]:
        model.partial_fit(row)
    assert model.threshold_ != before


@pytest.mark.parametrize(
    "strategy", ["quantile", QuantileThreshold(), lambda scores, c: 1.0]
)
def test_partial_fit_with_batch_only_strategy_raises(strategy, monkeypatch) -> None:
    model = DummyStreamingDetector(threshold_strategy=strategy).fit(X)
    center_before = model._center.copy()
    threshold_before = model.threshold_

    def unexpected(*args, **kwargs):
        pytest.fail("Batch-only threshold must reject before backend operations")

    monkeypatch.setattr(model, "_prepare_partial_fit", unexpected)
    monkeypatch.setattr(model, "_score_for_partial_fit", unexpected)
    monkeypatch.setattr(model, "_partial_fit_backend", unexpected)

    with pytest.raises(CapabilityError, match="batch-only"):
        model.partial_fit(X[0])
    np.testing.assert_array_equal(model._center, center_before)
    assert model.threshold_ == threshold_before


@pytest.mark.parametrize("strategy", [None, 0.5, "ewma"])
def test_partial_fit_validates_and_prepares_once(strategy, monkeypatch) -> None:
    model = DummyStreamingDetector(threshold_strategy=strategy).fit(X)
    original_validate = base_module.validate_input
    original_prepare = model._prepare_partial_fit
    original_score = model._predict_score_backend
    original_learn = model._partial_fit_backend
    events = []
    prepared_samples = []
    threshold_before = model.threshold_
    target = object()

    def validate(x, rules):
        events.append("validate")
        return original_validate(x, rules)

    def prepare(x):
        events.append("prepare")
        prepared = original_prepare(x)
        prepared_samples.append(prepared)
        return prepared

    def score(x):
        events.append("score")
        assert x is prepared_samples[0]
        return original_score(x)

    def learn(x, y=None):
        events.append("learn")
        assert x is prepared_samples[0]
        assert y is target
        original_learn(x, y)

    monkeypatch.setattr(base_module, "validate_input", validate)
    monkeypatch.setattr(model, "_prepare_partial_fit", prepare)
    monkeypatch.setattr(model, "_predict_score_backend", score)
    monkeypatch.setattr(model, "_partial_fit_backend", learn)

    if strategy == "ewma":
        assert model._threshold_engine is not None
        original_update = model._threshold_engine.update
        expected_score = float(original_score(X[:1])[0])

        def update(score, contamination):
            events.append("threshold")
            assert score == expected_score
            return original_update(score, contamination)

        monkeypatch.setattr(model._threshold_engine, "update", update)

    assert model.partial_fit(X[0], y=target) is model
    expected = ["validate", "prepare"]
    if strategy == "ewma":
        expected += ["score", "learn", "threshold"]
    else:
        expected += ["learn"]
        assert model.threshold_ == threshold_before
    assert events == expected


def test_partial_fit_accepts_streaming_threshold_instance() -> None:
    strategy = EWMAThreshold()
    model = DummyStreamingDetector(threshold_strategy=strategy).fit(X)
    before = model.threshold_
    model.partial_fit(np.full(4, 100.0))
    assert model._threshold_engine is strategy
    assert model.threshold_ != before


def test_partial_fit_invalid_input_does_not_reach_backend(monkeypatch) -> None:
    model = DummyStreamingDetector(threshold_strategy="ewma").fit(X)
    center_before = model._center.copy()
    threshold_before = model.threshold_

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid input must not reach backend preparation")

    monkeypatch.setattr(model, "_prepare_partial_fit", unexpected)
    for invalid in (X[:2], np.full(4, np.nan), np.full(4, np.inf)):
        with pytest.raises(DataFormatError):
            model.partial_fit(invalid)
    np.testing.assert_array_equal(model._center, center_before)
    assert model.threshold_ == threshold_before


@pytest.mark.parametrize(
    ("hook", "phase"),
    [
        ("_prepare_partial_fit", "partial_fit"),
        ("_score_for_partial_fit", "predict_score"),
        ("_partial_fit_backend", "partial_fit"),
    ],
)
def test_partial_fit_preserves_backend_error_phase(hook, phase, monkeypatch) -> None:
    model = DummyStreamingDetector(threshold_strategy="ewma").fit(X)
    before = model.threshold_

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(model, hook, fail)
    with pytest.raises(BackendError, match=phase) as exc:
        model.partial_fit(X[0])
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert model.threshold_ == before


def test_partial_fit_updates_backend_state() -> None:
    model = DummyStreamingDetector(threshold_strategy="ewma").fit(X)
    center_before = model._center.copy()
    model.partial_fit(np.full(4, 100.0))
    assert not np.allclose(center_before, model._center)


def test_streaming_threshold_state_survives_roundtrip(tmp_path) -> None:
    model = DummyStreamingDetector(threshold_strategy="ewma").fit(X)

    for row in X[:10]:
        model.partial_fit(row)

    path = tmp_path / "model.zip"
    model.save(str(path))
    loaded = DummyStreamingDetector().load(str(path))

    before = loaded.threshold_
    loaded.partial_fit(X[10])

    assert loaded.threshold_ != before
