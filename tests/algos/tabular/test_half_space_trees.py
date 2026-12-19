from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from omniad import get_detector

river_anomaly = pytest.importorskip("river.anomaly")


def test_hst_parity_with_raw_river(random_xy_dataset: tuple[Any, Any, Any]) -> None:
    """A. Parity: fit()'s learn/score loop must match a hand-rolled river loop."""
    X_train, _, _ = random_xy_dataset
    seed, n_trees, window_size = 7, 10, 50

    raw = river_anomaly.HalfSpaceTrees(
        n_trees=n_trees, window_size=window_size, seed=seed
    )
    raw_scores = []
    for row in X_train:
        x = {i: float(v) for i, v in enumerate(row)}
        raw_scores.append(raw.score_one(x))
        raw.learn_one(x)

    captured = []

    def capture(scores, contamination):
        captured.extend(scores)
        return float(np.quantile(scores, 1 - contamination))

    model = get_detector(
        "HalfSpaceTrees",
        n_trees=n_trees,
        window_size=window_size,
        random_state=seed,
        threshold_strategy=capture,
    ).fit(X_train)

    assert model._cached_train_scores is None
    np.testing.assert_allclose(captured, raw_scores, rtol=1e-8)


def test_hst_param_injection() -> None:
    """B. Injection."""
    X = np.random.default_rng(0).normal(size=(50, 4))
    model = get_detector("HalfSpaceTrees", n_trees=13, window_size=77).fit(X)
    assert model.backend_model.n_trees == 13
    assert model.backend_model.window_size == 77


def test_hst_determinism(random_xy_dataset: tuple[Any, Any, Any]) -> None:
    """C. Determinism."""
    X_train, X_test, _ = random_xy_dataset

    def make_and_score(seed: int) -> npt.NDArray[Any]:
        model = get_detector("HalfSpaceTrees", window_size=50, random_state=seed)
        return model.fit(X_train).predict_score(X_test)

    np.testing.assert_allclose(make_and_score(42), make_and_score(42), rtol=1e-8)
    assert not np.allclose(make_and_score(42), make_and_score(99))


@pytest.mark.parametrize("strategy", [None, 0.5, "ewma", "streaming_quantile"])
def test_hst_partial_fit_reuses_feature_dictionary(strategy, monkeypatch) -> None:
    X = np.random.default_rng(42).random((40, 3))
    model = get_detector(
        "HalfSpaceTrees",
        random_state=42,
        n_trees=5,
        window_size=10,
        threshold_strategy=strategy,
    ).fit(X)

    original_prepare = model._row_to_dict
    original_score = model.backend_model.score_one
    original_learn = model.backend_model.learn_one
    events = []
    prepared = []

    def encode(row):
        events.append("encode")
        features = original_prepare(row)
        prepared.append(features)
        return features

    def score(features):
        events.append("score")
        assert features is prepared[0]
        return original_score(features)

    def learn(features):
        events.append("learn")
        assert features is prepared[0]
        original_learn(features)

    monkeypatch.setattr(model, "_row_to_dict", encode)
    monkeypatch.setattr(model.backend_model, "score_one", score)
    monkeypatch.setattr(model.backend_model, "learn_one", learn)

    model.partial_fit(X[0])
    expected = (
        ["encode", "score", "learn"]
        if isinstance(strategy, str)
        else ["encode", "learn"]
    )
    assert events == expected


def test_hst_stream_matches_raw_river_and_ewma_at_every_step() -> None:
    rng = np.random.default_rng(42)
    train = rng.random((40, 3))
    stream = rng.random((35, 3))
    raw = river_anomaly.HalfSpaceTrees(n_trees=5, window_size=10, seed=42)
    scores = []
    for row in train:
        features = dict(enumerate(map(float, row)))
        scores.append(float(raw.score_one(features)))
        raw.learn_one(features)

    mean = float(np.mean(scores))
    variance = float(np.var(scores))
    model = get_detector(
        "HalfSpaceTrees",
        random_state=42,
        n_trees=5,
        window_size=10,
        threshold_strategy="ewma",
    ).fit(train)
    assert model.threshold_ == pytest.approx(mean + 3 * variance**0.5)

    for row in stream:
        features = dict(enumerate(map(float, row)))
        score = float(raw.score_one(features))
        threshold = mean + 3 * variance**0.5
        assert model.predict_score(row[None, :])[0] == pytest.approx(score)
        assert model.predict(row[None, :])[0] == int(score > threshold)

        raw.learn_one(features)
        delta = score - mean
        mean += 0.05 * delta
        variance = 0.95 * (variance + 0.05 * delta**2)
        model.partial_fit(row)

        assert model.threshold_ == pytest.approx(mean + 3 * variance**0.5)
        assert model.predict_score(row[None, :])[0] == pytest.approx(
            raw.score_one(features)
        )

    expected = [raw.score_one(dict(enumerate(map(float, row)))) for row in stream]
    np.testing.assert_allclose(model.predict_score(stream), expected)


def test_hst_partial_fit_streams(random_xy_dataset: tuple[Any, Any, Any]) -> None:
    """D. Domain logic: fit() then partial_fit() is this adapter's flagship workflow."""
    X_train, X_test, _ = random_xy_dataset
    model = get_detector("HalfSpaceTrees", window_size=50, random_state=1).fit(X_train)
    before = model.threshold_
    for row in X_test[:20]:
        model.partial_fit(row)
    assert model.threshold_ != before


@pytest.mark.parametrize("strategy", [None, 0.5, "ewma"])
def test_hst_fit_uses_same_primitives_as_partial_fit(monkeypatch, strategy) -> None:
    """Batch fit uses score-before-learn only when calibrating a threshold."""
    X = np.random.default_rng(0).random((40, 3))
    kwargs = dict(random_state=42, window_size=10, n_trees=5)
    model = get_detector("HalfSpaceTrees", threshold_strategy=strategy, **kwargs)
    reference = get_detector("HalfSpaceTrees", threshold_strategy="ewma", **kwargs)
    reference.fit(X)
    backend = model._build_backend()
    monkeypatch.setattr(model, "_build_backend", lambda: backend)

    calls = []
    original_learn = backend.learn_one
    original_score = backend.score_one

    def counting_learn(x):
        calls.append("learn")
        return original_learn(x)

    def counting_score(x):
        calls.append("score")
        return original_score(x)

    monkeypatch.setattr(backend, "learn_one", counting_learn)
    monkeypatch.setattr(backend, "score_one", counting_score)

    model.fit(X)

    expected = ["score", "learn"] if strategy == "ewma" else ["learn"]
    assert calls == expected * len(X)
    assert model._cached_train_scores is None
    threshold = reference.threshold_ if strategy == "ewma" else strategy
    assert model.threshold_ == threshold

    # Scoring must not affect the fitted River model or later learning.
    future = np.random.default_rng(1).random((20, 3))
    np.testing.assert_array_equal(
        model.predict_score(future), reference.predict_score(future)
    )
    for row in future:
        model.partial_fit(row)
        reference.partial_fit(row)
    np.testing.assert_array_equal(
        model.predict_score(future), reference.predict_score(future)
    )
