# OmniAD

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/Ronshin-Vsevolod/omniad/actions/workflows/ci.yml/badge.svg)](https://github.com/Ronshin-Vsevolod/omniad/actions)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)

**One Python API for anomaly detection in tables, streams, text, time series and images.**

OmniAD gives detectors built with scikit-learn, River, PyTorch and Hugging Face Transformers a common interface. Whether you’re reviewing backup logs or inspecting images for defects, use `fit` to learn from examples, `predict_score` to rank new observations and `predict` to flag anomalies.

[Quick start](#quick-start) · [Compare with scikit-learn](#the-same-task-with-scikit-learn) · [Choose a detector](#choose-a-detector) · [Explore the API](#explore-the-api) · [Documentation](#documentation)

## Quick start

From the repository root, install OmniAD in a Python 3.9+ environment. The base package includes everything you need for this example.

```bash
python -m pip install .
```

Try it on a small backup log. The history contains 100 messages and no labels. You can run it on a CPU without downloading a model.

```python
from omniad import get_detector

history = ["backup started"] * 48 + ["backup completed"] * 48 + ["backup failed"] * 4
events = ["backup started", "backup failed", "backup completed"]

model = get_detector("TfidfDetector", contamination=0.10, random_state=42)
model.fit(history)
labels = model.predict(events)
print([event for event, flag in zip(events, labels) if flag])
```

```text
['backup failed']
```

The model flags the rare message. It has no built-in rule for the word `failed`. If failures became routine in the training data, rarity alone would be a poor way to find them.

### Read the results

- **Scores** from `model.predict_score(events)` rank observations within a model. Higher means more unusual. Scores from different detectors can have different scales.
- **Labels** are `1` for an anomaly and `0` otherwise. Only a score strictly above `model.threshold_` triggers an alert.
- **Thresholds** determine how sensitive the detector is. Here `contamination=0.10` selects the 90th percentile of training scores. Ties leave just four training messages above it. Use `model.predict(events, threshold=0.2)` to try a different cutoff for one call.

## The same task with scikit-learn

Now rank the incoming messages and measure which features influence the scores. Both versions use `history` and `events` from the quick start. TF-IDF converts words into numeric features, and an Isolation Forest scores each message. Stop before the shuffle loop if you only need scores and labels.

### Without OmniAD

```python
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer

# Learn the vocabulary only from historical messages.
vectorizer = TfidfVectorizer(max_features=1000)
train = vectorizer.fit_transform(history)
batch = vectorizer.transform(events)
forest = IsolationForest(n_jobs=-1, random_state=42).fit(train)

# Reverse the score direction and calibrate a cutoff on the training set.
train_scores = -forest.decision_function(train)
cutoff = np.quantile(train_scores, 0.90)
scores = -forest.decision_function(batch)
labels = (scores > cutoff).astype(int)

# Measure how much each feature changes the scores when shuffled.
rng = np.random.default_rng(42)
values = train.toarray()
baseline = -forest.decision_function(values)
importance = np.zeros(values.shape[1])
for column in range(values.shape[1]):
    changes = []
    for _ in range(3):
        shuffled = values.copy()
        rng.shuffle(shuffled[:, column])
        perturbed = -forest.decision_function(shuffled)
        changes.append(np.mean(np.abs(baseline - perturbed)))
    importance[column] = np.mean(changes)

if importance.sum() > 0:
    importance /= importance.sum()
```

### With OmniAD

```python
from omniad import get_detector

model = get_detector("TfidfDetector", contamination=0.10, random_state=42)
model.fit(history)
scores = model.predict_score(events)
labels = model.predict(events)
importance = model.get_feature_importances(history, random_state=42)
```

Both versions produce the same scores, labels (`[0, 1, 0]`) and normalized feature importances in this example. OmniAD keeps the vocabulary, score direction and cutoff with the detector.

`get_feature_importances` measures how much scores change when each feature is shuffled across messages. It describes the batch as a whole. For TF-IDF, this optional step creates a dense matrix, which can be expensive for large vocabularies.

## Choose a detector

| Your data | Name for `get_detector` | What you get | Install extra |
| --- | --- | --- | --- |
| Numeric rows | `IsolationForest` | Rank unusual rows and inspect feature importance | Base |
| Streaming measurements | `HalfSpaceTrees` | Update the fitted model one observation at a time with `partial_fit` | `streaming` |
| Logs or documents | `TfidfDetector` | Score word patterns or use `ngram_range=(1, 2)` to include pairs | Base |
| Documents with varied wording | `BertDetector` | Score embeddings from a pretrained transformer | `text,deep` |
| Sensor sequences | `LSTM` | Compare each window's final observation with its reconstruction | `deep` |
| Images | `ConvAutoencoder` | Score images and locate reconstruction errors with `predict_map` | `deep` |

Install extras from the repository root. BERT needs both PyTorch and Transformers, plus access to the pretrained model and tokenizer on first use.

```bash
python -m pip install ".[text,deep]"  # BERT, LSTM and ConvAutoencoder
python -m pip install ".[streaming]"  # HalfSpaceTrees
```

## Explore the API

### Look up an algorithm before you train it

Filter by input type or by a capability you need. `describe` prints the selected algorithm’s defaults and returns a `DetectorInfo` object without constructing a model.

```python
from omniad import describe, list_detectors

text_models = list_detectors(domain="text")  # ['BertDetector', 'TfidfDetector']
by_feature = list_detectors(capability="feature_importance")
info = describe("IsolationForest")
```

```text
<IsolationForest> (IsolationForestAdapter)
Domain: tabular
Capabilities: Feature Importances
Presets: fast, accurate
Parameters:
  n_estimators = 100
  contamination = 0.1
  n_jobs = -1
  random_state = None
```

Filtering by domain lists registered detectors even if their extras are missing. Capability searches skip detectors whose dependencies are missing. `describe` needs the selected detector's dependencies. Use `info = describe("IsolationForest", verbose=False)` to read `info.params`, `info.presets` and `info.capabilities` in your own code without printing the summary.

### Switch from messages to measurements

Suppose you also record how long each backup takes. Pass numeric rows directly to `IsolationForest`. The `fast` preset starts with 50 trees. An explicit `n_estimators=80` overrides that setting.

```python
from omniad import get_detector

durations = [[10], [12], [11], [10], [11], [12], [70]]  # seconds
forest = get_detector("IsolationForest", preset="fast", n_estimators=80, random_state=42)
forest.fit(durations)
print(forest.predict([[11], [69]]))
print(forest)
```

```text
[0 1]
<IsolationForestAdapter>
Fitted: True
Capabilities:
  - Feature Importances  -> model.get_feature_importances(X)
```

In Jupyter, leave `forest` as the last expression in a cell to see its fitted state and extra methods.

<b>IsolationForestAdapter</b> (fitted=True)
<table><tr><td>Feature Importances</td><td><code>model.get_feature_importances(X)</code></td></tr></table>

Check `forest.capabilities["feature_importance"]` in code before calling `forest.get_feature_importances(durations)`. For parameter descriptions and method help, use `help(type(forest))` or `help(forest.predict)`.

## Save a fitted detector

Keep the fitted vocabulary, forest and threshold together. In the log example, the restored detector accepts raw messages immediately.

```python
model.save("backup.zip")
restored = get_detector("TfidfDetector").load("backup.zip")
print(restored.predict(events))  # [0 1 0]
```

Only load archives you trust. Loading an archive can execute Python code.

## Plot scores

Run `python -m pip install ".[viz]"` from the repository root. Then plot the historical scores to see where the fitted cutoff falls.

```python
from omniad.viz import plot_anomaly_scores

plot_anomaly_scores(model.predict_score(history), threshold=model.threshold_)
```

## Documentation

- [Technical design](TDD.md) — architecture diagrams, detector behavior and persistence.
- [Benchmark guide](benchmarks/README.md) — reproduce comparisons with native pipelines and interpret timing results.
- [Test suite guide](tests/README.md) — run the tests and check which optional dependencies they need.
- [Contributing](CONTRIBUTING.md) — set up a development environment and contribute changes.

## License

[Apache License 2.0](LICENSE)
