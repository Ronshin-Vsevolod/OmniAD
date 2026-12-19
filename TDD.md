# OmniAD — Technical Design Document

OmniAD gives anomaly detectors from scikit-learn, River, PyTorch, and Hugging Face Transformers a common Python interface. The framework owns the detector lifecycle. Each adapter defines how to interpret its inputs, run its backend, and turn backend output into anomaly scores.

This document follows the implementation in [omniad/](omniad/). For installation and first use, see the [project README](README.md). For experiment configuration and report interpretation, see the [benchmark guide](benchmarks/README.md).

## 1. Design principles and public contract

| Operation | Contract |
| --- | --- |
| `fit(X, y=None)` | Validate a training batch, fit the backend, calibrate the configured threshold, and return the detector. |
| `predict_score(X)` | Return a one-dimensional NumPy array. Larger values indicate more anomalous observations. A windowed model can produce fewer scores than input rows. |
| `predict(X, threshold=None)` | Require a fitted detector and produce integer labels. A score strictly above the threshold gives `1`. Equality gives `0`. An explicit threshold applies to this call only. |
| `partial_fit(x, y=None)` | Update an incremental detector with one observation after an initial `fit`. See [streaming](#43-incremental-learning). |
| `save(filepath)` and `load(filepath)` | Write a ZIP archive and restore it into a compatible detector instance. See [persistence](#6-serialization-protocol). |

A common score direction makes thresholding consistent. Score magnitudes remain specific to the model and its configuration. Use `predict_score` when a downstream consumer needs a ranking. Use `predict` when it needs a binary decision.

**Ownership.** [BaseDetector](omniad/core/base.py) coordinates validation, training, calibration, prediction, and persistence. An adapter supplies the backend hooks. Mixins describe optional operations. The low-level `backend_model` property exposes the object chosen by the adapter and raises `ModelNotFittedError` while that object is absent.

**Data movement.** Validation can preserve an existing array or sparse matrix. Conversion, materializing windows, moving tensors, and producing dense vectors for a delegated operation can allocate memory. Each domain documents its own input and output shapes below.

## 2. Architecture and discovery

The application asks the factory for a detector, then calls methods on the returned instance. The diagram follows those calls through the framework. The adapter template connects shared lifecycle operations to a particular backend.

```mermaid
flowchart TD
    App["Application"] -->|get_detector| Factory["Factory and registry"]
    Factory -->|Construct| Detector["Concrete detector"]
    App -->|Call public methods| Detector
    Detector --> Core["BaseDetector lifecycle"]
    Detector --> Mixins["Optional capabilities"]
    Core --> Validation["Input validation"]
    Core --> Hooks["Adapter template and backend hooks"]
    Core --> Thresholds["Threshold strategies"]
    Hooks --> Backend["Backend library"]
```

### Factory and registry

The public [factory](omniad/__init__.py) resolves an algorithm name to a concrete Python class. The following diagram shows runtime resolution. The table below it shows inheritance and backend ownership.

```mermaid
flowchart TD
    Call["get_detector(name, **kwargs)"] --> Merge["Merge preset and explicit arguments"]
    Merge --> Resolve["Look up the registry entry"]
    Describe["describe(name)"] --> Resolve
    Resolve --> Check{"Required packages available?"}
    Check -->|No| Missing["ImportError"]
    Check -->|Yes| Import["Import the selected adapter class"]
    Import -->|get_detector| Instance["Construct the detector"]
    Import -->|describe| Info["Return DetectorInfo"]
```

- The [registry](omniad/registry.py) stores the module path, domain, and dependency groups. The resolver expects a class named `<registered name>Adapter`. Unknown algorithms and presets raise `ConfigError`. A missing class in a resolved module raises `AttributeError`.
- [Presets](omniad/presets.py) are per-algorithm defaults. Explicit keyword arguments override preset values. For example, `get_detector("IsolationForest", preset="fast", n_estimators=80)` keeps the preset's `n_jobs` and selects 80 trees.
- `list_detectors()` and domain filtering use registry metadata alone. Filtering by `capability` resolves candidate classes and skips adapters that raise `ImportError`. `describe(name, verbose=False)` returns constructor parameters, domain, class capabilities, and preset names without constructing a model.

### Adapter families

All six registered detectors reach `BaseDetector` through a template in [core/adapters/](omniad/core/adapters/). The two text adapters also inherit `BaseCompositionAdapter` for optional operations on another detector.

| Registered name | Main template | Object exposed by `backend_model` | Optional groups |
| --- | --- | --- | --- |
| [IsolationForest](omniad/algos/tabular/iforest.py) | `BaseSklearnAdapter` | Fitted scikit-learn estimator | Base install |
| [HalfSpaceTrees](omniad/algos/tabular/half_space_trees.py) | `BaseRiverAdapter` | River HalfSpaceTrees instance | `streaming` |
| [LSTM](omniad/algos/timeseries/lstm.py) | `BaseTorchAdapter` | Trained recurrent network | `deep` |
| [ConvAutoencoder](omniad/algos/cv/autoencoder.py) | `BaseTorchAdapter` | Trained image autoencoder | `deep` |
| [TfidfDetector](omniad/algos/text/tfidf.py) | `BaseRepresentationAdapter` | Inner detector's backend | Base install |
| [BertDetector](omniad/algos/text/bert.py) | `BaseTransformersAdapter`, derived from `BaseRepresentationAdapter` | Transformer encoder | `text` and `deep` |

The distinction between the last two rows matters for profiling and persistence. Accessing a single backend object can omit the vectorizer, the inner detector, or the outer threshold.

## 3. Data flow and declarative validation

An adapter declares rule names in `get_validation_rules()`. [validate_input](omniad/utils/validation.py) turns that set into an ordered plan and applies each rule to the preceding rule's output.

```mermaid
flowchart TD
    Rules["Adapter rule set"] --> Lookup{"Cached plan for this rule set?"}
    Lookup -->|No| Resolve["Check names and apply global order"]
    Resolve --> Plan["Tuple of rule functions"]
    Lookup -->|Yes| Plan
    Input["Current input"] --> Run["Run selected rules in order"]
    Plan --> Run
    Run -->|Valid| Output["Normalized input"]
    Run -->|Invalid data| Error["DataFormatError"]
    Register["Register or replace a rule"] -.->|Invalidate plans| Lookup
```

The module caches up to 128 plans keyed by a `frozenset`. Each validation runs on the current data. No data, validation outcomes, or plans are stored on a detector. An unknown rule name raises `ValueError` during plan resolution.

The built-in order is `domain_text`, `domain_image`, `to_numpy`, `reject_sparse`, `require_2d`, `require_single_row`, `reject_nan`, then `require_float32`. Only declared rules run.

| Input path | Behavior that affects callers |
| --- | --- |
| Default numeric batch | Convert to NumPy, reject sparse input, require two dimensions, and check for NaN and infinity. A vector of length N becomes N rows with one feature. |
| Single update | Replace `require_2d` with `require_single_row`. A vector of length F becomes one row with F features. Reject multiple rows. |
| Isolation Forest | Remove `reject_sparse`. The finite-value check examines the stored sparse values without densifying the matrix. |
| Torch | Remove `require_2d` and request `float32`. The concrete adapter determines the meaningful rank. The image adapter also selects `domain_image`. |
| Text | Select `domain_text`. Accept a nonempty list of nonblank strings or a supported NumPy array that converts to such a list. |

Use `register_validation_rule(name, fn, after=...)` during configuration. Replacing a rule invalidates plans used by existing instances. A name occurs once in the execution order. Avoid modifying the registry during validation. Incremental adapters that add normalization in `_validate` must preserve equivalent behavior in `_validate_single`.

### Backend errors

[backend_boundary](omniad/utils/errors.py) preserves [OmniAD exceptions](omniad/core/exceptions.py) derived from `AnomalyLibError`. Other exceptions raised inside a protected backend operation become `BackendError` with the detector name, phase, and original exception as `__cause__`. Decorated capability methods use the same mechanism. Validation, configuration, threshold resolution, and file handling outside a boundary can raise their own errors.

## 4. Detector lifecycle and core mechanics

### 4.1. Fitting and calibration

`BaseDetector.fit` clears `_cached_train_scores` on entry, validates the input, invokes `_set_seed()`, and calls `_fit_backend(X, y)`. The fitted flag is set after calibration succeeds. A `finally` block clears temporary training scores on every exit, including failed fits and refits. This cleanup does not roll back arbitrary mutations to the backend.

```mermaid
flowchart TD
    Fit["Train the backend"] --> Policy{"Threshold strategy"}
    Policy -->|Disabled| NoneT["Clear threshold and engine"]
    Policy -->|Numeric| Fixed["Store the fixed threshold"]
    Policy -->|Estimated| Cache{"Training scores available?"}
    Cache -->|Yes| Reuse["Consume cached scores"]
    Cache -->|No| Compute["Call predict_score on training data"]
    Reuse --> Calibrate["Fit threshold engine"]
    Compute --> Calibrate
    Calibrate --> Ready["Mark fitted and return self"]
    Fixed --> Ready
    NoneT --> Ready
```

`_requires_training_scores()` lets adapters skip calibration-only work for fixed and disabled thresholds. The scikit-learn and Torch templates can provide post-fit scores. River collects scores before learning each training row. Representation-based adapters reuse their training vectors.

The base seed hook is a no-op. The Torch template seeds NumPy, PyTorch, available CUDA generators, and the DataLoader shuffle generator when `random_state` is supplied. Other adapters pass seeds to their backend or implement their own hook. Reproducibility still depends on the backend, device, data order, and environment.

### 4.2. Scoring and threshold policies

The public `predict_score` validates the input and calls `_predict_score_backend`. The core allows this path during calibration before setting the fitted flag. `predict` checks that flag, obtains scores, selects the explicit threshold or `threshold_`, and applies `scores > threshold`. With no threshold available, `predict` raises `ValueError`.

| `threshold_strategy` | Calibration behavior | Incremental use |
| --- | --- | --- |
| `None` | Leave `threshold_` unset | Learn without threshold updates |
| Number | Use the supplied value | Learn with a fixed threshold |
| `quantile` | Quantile at `1 - contamination`, the base default | Batch only |
| `sigma3`, `iqr` | Mean plus three standard deviations, or Q3 plus 1.5 times the interquartile range | Batch only |
| `ewma` | Initialize running mean and variance, the River default | Update exponentially weighted statistics |
| `streaming_quantile` | Initialize a River streaming quantile estimator | Update the estimator per observation |

The [threshold registry](omniad/utils/thresholds.py) resolves named strategies, strategy classes and instances, and custom functions. Plain functions are wrapped as batch-only strategies. `supports_streaming()` checks whether the strategy overrides `update`.

[Score metrics](omniad/core/metrics.py) reduce all axes except the batch axis to produce one reconstruction error per sample. The built-ins are `mse`, `mae`, `rmse`, `log_cosh`, and `huber`. They operate directly on arrays or tensors. For example, `log_cosh` selects the math library from the target type, so a Torch tensor can stay on its device.

Torch adapters resolve `score_metric` for inference separately from the training criterion, which defaults to `MSELoss`. Changing the score metric alone leaves the optimizer and training loss unchanged.

### 4.3. Incremental learning

`partial_fit` requires `IncrementalLearningMixin`, a prior successful fit, and a compatible threshold policy. A failed precondition raises `CapabilityError` before learning. The following sequence shows one update with [HalfSpaceTrees](omniad/algos/tabular/half_space_trees.py).

```mermaid
sequenceDiagram
    participant Caller
    participant Core as BaseDetector
    participant River as River adapter
    participant Engine as Threshold engine
    Caller->>Core: partial_fit(x)
    Core->>Core: Check capability, fit, threshold and input
    Core->>River: Prepare one feature dictionary
    River-->>Core: Prepared observation
    opt Online threshold active
        Core->>River: score_one before learning
        River-->>Core: Pre-update score
    end
    Core->>River: learn_one with the same dictionary
    opt Online threshold active
        Core->>Engine: update(score, contamination)
        Engine-->>Core: New threshold
    end
    Core-->>Caller: Updated detector
```

The [River template](omniad/core/adapters/river_adapter.py) implements `_prepare_partial_fit`, `_score_for_partial_fit`, and `_partial_fit_backend`. The core keeps no prepared row or score between public calls. A caller that needs a label for the current event should call `predict` before `partial_fit`. With an online threshold, the update performs its own internal score even if the caller already requested a prediction.

### 4.4. Representation and composition

The [representation template](omniad/core/adapters/representation_adapter.py) separates feature extraction from fitting a downstream detector. The [composition mixin](omniad/core/adapters/composition_adapter.py) handles delegation of optional operations. These responsibilities are independent.

```mermaid
flowchart TD
    Train["Training input"] --> Produce["_fit_representation"]
    Produce --> Z["Training vectors Z"]
    Z --> Inner["_fit_on_representation"]
    Inner --> Need{"Outer calibration needs scores?"}
    Need -->|Yes| Score["_score_representation"]
    Z -.->|Reuse the same vectors| Score
    Score --> Cache["Cache scores for outer calibration"]
    Need -->|No| Done["Skip outer scoring"]
    New["New input"] --> Transform["_transform_representation"]
    Transform --> Infer["Score new vectors with fitted detector"]
```

The downstream fit must preserve the values of `Z` and the producer's state. Isolate any in-place numerical changes in the adapter. The template retains only scores for calibration. At prediction time, `_transform_representation` uses the fitted producer. The outer detector requests the inner detector's continuous scores and applies its own threshold. Both thresholds have independent state.

[Embedding detector selection](omniad/utils/detectors.py) maintains an explicit list of eligible inner detectors. The built-in choice is `IsolationForest`. Adding a registered algorithm to that list also requires verifying that it accepts the representation produced by the host adapter.

## 5. Domain-specific implementations

### 5.1. Tabular data

[BaseSklearnAdapter](omniad/core/adapters/sklearn_adapter.py) builds an estimator from its keyword arguments and parameter mappings, then applies explicit `backend_options` last. For scoring it prefers `decision_function` and falls back to `score_samples`. Isolation Forest uses the template's score inversion so that anomalous samples have higher scores. The OmniAD threshold converts these scores to labels.

HalfSpaceTrees converts each row to a dictionary keyed by feature index. Its initial batch fit uses River's `score_one` before `learn_one` when calibration needs scores. With a fixed or disabled threshold it only learns. During ordinary batch prediction the adapter only scores rows.

### 5.2. Time series

[LSTMAdapter](omniad/algos/timeseries/lstm.py) accepts a two-dimensional series or a batch of prebuilt windows. For `T` time steps, `F` features, and window length `W`, the default stride of one produces `N = T - W + 1` windows. [create_windows](omniad/utils/timeseries.py) constructs a strided view and returns a copy for use by PyTorch. A series shorter than the window raises `DataFormatError`.

```mermaid
flowchart TD
    Series["Series (T, F)"] --> Window["Create overlapping windows"]
    Window --> Batch["Windows (N, W, F)"]
    Ready["Prebuilt windows"] --> Batch
    Batch --> Net["LSTM and last-step linear projection"]
    Batch --> Target["Select last-step target columns"]
    Net --> Expected["Expected values (N, K)"]
    Expected --> Metric["Per-window reconstruction error"]
    Target --> Metric
    Metric --> Scores["N anomaly scores"]
```

The network sees the complete window including its final observation. The training target and score both use that **same final observation**. By default `K = F`. Setting `target_cols` restricts the output to those columns while retaining all input features. This operation reconstructs selected values at the window endpoint. A future-step forecast would require shifting the target.

For 90 test steps and `W = 10`, the output has 81 scores aligned with zero-based indices 9 through 89. `predict_expected` returns the projected values for those endpoints.

### 5.3. Text

[TfidfDetector](omniad/algos/text/tfidf.py) fits a vocabulary with `fit_transform` and reuses it with `transform`. Its training and scoring paths pass a sparse matrix to the inner detector. Delegated capability calls use `_to_vectors`, which materializes a dense array.

[BertDetector](omniad/algos/text/bert.py) uses [BaseTransformersAdapter](omniad/core/adapters/transformers_adapter.py) to load a tokenizer and a fixed encoder. The encoder runs in evaluation mode without gradients. Fitting the detector trains the downstream model on document vectors.

```mermaid
flowchart TD
    Docs["Validated text"] --> Mode{"Chunking enabled?"}
    Mode -->|No| Batch["Batch tokenize, pad and truncate"]
    Mode -->|Yes| Tokens["Tokenize each document"]
    Tokens --> Long{"Exceeds max_length?"}
    Long -->|No| Batch
    Long -->|Yes| Split["Split tokens and restore boundary tokens"]
    Batch --> Single["Encode and pool each text"]
    Split --> Many["Encode and pool each chunk"]
    Many --> Aggregate["Aggregate chunk vectors"]
    Single --> Vectors["One vector per document"]
    Aggregate --> Vectors
    Vectors --> Detector["Inner detector scores"]
```

[Pooling and chunk aggregation](omniad/utils/text.py) operate on different axes. Pooling selects the first token (`cls`) or uses an attention-mask-weighted mean (`mean`). A long document reserves two positions per chunk for boundary tokens. Aggregation averages chunk vectors (`mean`), selects the vector with the largest L2 norm (`max`), or takes the `first` or `last` vector. The default `chunking_strategy=None` uses truncation.

### 5.4. Computer vision and shared Torch execution

[BaseTorchAdapter](omniad/core/adapters/torch_adapter.py) selects the device, builds a model from the input dimension, and trains with a shuffled DataLoader. The default optimizer is Adam. Batched inference uses evaluation mode and `torch.inference_mode()`. The library's `device="auto"` selects CUDA when available and CPU otherwise.

[ConvAutoencoderAdapter](omniad/algos/cv/autoencoder.py) accepts `(N, C, H, W)` images with one or three channels. Image validation scales `uint8` by 255 and leaves floating-point intensities unchanged. Use spatial dimensions divisible by four with the default two-stage encoder and decoder to preserve the image size. A custom `model_fn(in_channels)` must return a module whose output matches the input shape.

| Method | Output | Reduction |
| --- | --- | --- |
| `predict_expected` | `(N, C, H, W)` | Reconstructed images |
| `predict_score` | `(N,)` | Configured per-image score metric |
| `predict_map` | `(N, H, W)` | Squared reconstruction error averaged across channels only, independent of `score_metric` |

## 6. Serialization protocol

[BaseDetector.save](omniad/core/base.py) stages files in a temporary directory and packs them into a ZIP archive at the destination. Use a path ending in `.zip` because the writer replaces the final extension. The wrapper and adapter own different parts of the saved state.

```mermaid
flowchart TD
    Save["save"] --> Meta["metadata.json"]
    Save --> State["attributes.pkl"]
    Save --> Backend["backend/"]
    Meta --> Info["Class, version, contamination, threshold"]
    State --> Restore["Restore wrapper attributes"]
    Backend --> Load["Adapter restores native state"]
    Restore -->|Before backend load| Load
    Load --> Ready["Mark the receiving instance fitted"]
```

`metadata.json` records descriptive information. `load` restores the receiving instance from `attributes.pkl` and the adapter files. It does not select a class from the metadata. Instantiate the matching detector first. Use only trusted archives because restoring joblib and pickle data can execute code.

The wrapper collects `_serialization_exclude` across the method resolution order. This keeps the primary backend, transient training scores, and adapter-owned objects out of the generic state. Each adapter implements `_save_backend` and `_load_backend`.

| Family | Files under `backend/` | Restore behavior |
| --- | --- | --- |
| scikit-learn, River | `model.joblib` | Load the fitted estimator. Stateful thresholds such as EWMA are part of the wrapper state. |
| Torch | `model.pt` | Rebuild the model from saved configuration and `n_features_in_`, resolve the score metric, and load the state dictionary on the selected device. |
| TF-IDF | `vectorizer.joblib`, `detector.zip` | Restore the vocabulary and the nested detector, then reconnect its backend. |
| BERT | `transformer_config.json`, `detector.zip`, optional `transformer_weights.pt` | Initialize the tokenizer and encoder from `model_name`, apply stored weights when present, and restore the nested detector. |

The BERT default is `save_weights=False`. Even with saved weights, loading initializes the pretrained model and tokenizer first. Keep the referenced resources available locally or through the configured model source.

Custom metric, threshold-function, pooling, and chunking callables must have registered names for serialization. Register the same functions in the loading process. The wrapper stores a function threshold by name and resolves it again when needed.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omniad import get_detector

X = np.random.default_rng(42).normal(size=(50, 3))
model = get_detector("IsolationForest", random_state=42, n_jobs=1).fit(X)
with TemporaryDirectory() as directory:
    archive = str(Path(directory) / "detector.zip")
    model.save(archive)
    restored = get_detector("IsolationForest").load(archive)
    np.testing.assert_allclose(restored.predict_score(X), model.predict_score(X))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
```

## 7. Capabilities, explainability, and visualization

[CAPABILITY_REGISTRY](omniad/core/mixins.py) associates each capability with a mixin, a slug, a display label, usage guidance, and a delegation flag. `get_capabilities()` reports class-level slugs. The instance property `capabilities` maps known slugs to booleans. For a composite detector, class discovery uses the default inner detector and instance discovery uses the configured one.

| Slug | Public method | Direct implementations | Delegatable |
| --- | --- | --- | --- |
| `feature_importance` | `get_feature_importances(X)` | IsolationForest | Yes |
| `reconstruction` | `predict_expected(X)` | LSTM, ConvAutoencoder | Yes |
| `segmentation` | `predict_map(X)` | ConvAutoencoder | No |
| `incremental_learning` | `partial_fit(x)` | HalfSpaceTrees | No |

Delegation requires a fitted inner detector supporting the requested operation. In a text pipeline, feature importance describes vector dimensions. For TF-IDF these correspond to vocabulary features. For BERT they are embedding coordinates. The transformed representation has no image layout, and an incremental update would need to coordinate two threshold states.

The default feature importance method is `permutation`. It shuffles one feature at a time, averages absolute changes in anomaly scores over repeats, and normalizes the importances when their sum is positive. Explicit `method="native"` requires the backend's `feature_importances_` attribute and raises `CapabilityError` if it is missing.

The optional [visualization package](omniad/viz/__init__.py) consumes results through `plot_anomaly_scores`, `plot_scatter_2d`, `plot_timeseries_anomalies`, and `plot_anomaly_heatmap`. The time-series plot aligns shorter window outputs by padding the beginning with NaNs.

## 8. Benchmarking and quality assurance

The [benchmark package](benchmarks/README.md) runs experiments separately from the detector lifecycle. Built-in A/B scenarios compare the public OmniAD pipeline with an independently constructed native pipeline on the same data and device. An Isolation Forest A/A control runs two native copies to expose timing variability.

```mermaid
flowchart TD
    YAML["Suite YAML"] --> Plan["Validate and expand scenarios"]
    Plan --> Worker["Start an isolated worker group"]
    Worker --> Check["Verify outputs on separate state"]
    Check --> Gate{"Labels and observation IDs match?"}
    Gate -->|No| Diagnostic["Record verdict and exclude comparison"]
    Gate -->|Yes| Trials["Warm up and time paired rounds"]
    Diagnostic --> Store["Persist scenario records"]
    Trials --> Store
    Store --> Report["Generate Markdown and CSV reports"]
    Report --> Eligible{"Complete comparable phase?"}
    Eligible -->|Yes| Paired["Report paired estimates"]
    Eligible -->|No| Reasons["Report status and reasons"]
```

- **Configuration.** [Configuration](benchmarks/config.py) and [planning](benchmarks/planning.py) resolve profiles and matrices without running models. A scenario specifies the dataset, subjects, workload, phases, comparison, metrics, and measurement budget. Providers execute trusted Python code.
- **Execution.** The [controller](benchmarks/engine.py) launches sequential [worker groups](benchmarks/scenario_worker.py). Each worker runs both sides. The built-in comparator checks ordered observation identities and exact binary labels. Agreement establishes equivalence for the tested outputs. Detection quality requires an evaluation against ground truth.
- **Timing.** The [measurement engine](benchmarks/measurement.py) times execution and the user-facing result. Setup, warmup, functional checks, and cleanup are outside the timer. Fresh state is required for independent fits and mutable streams. Declared read-only predictions can reuse fitted state, with times normalized by call count.
- **CUDA.** [Torch workloads](benchmarks/providers/workloads.py) request synchronization before the timer and after every timed call. Functional verification checks actual device placement. CUDA runs require an explicit indexed device with no automatic CPU fallback. BERT tokenization and Isolation Forest remain on CPU.
- **Evidence.** [Result storage](benchmarks/result_store.py) keeps the manifest, resolved configuration, environment, checkpoints, and scenario records. [Reporting](benchmarks/reporting.py) can rebuild tables offline. It uses paired ratios within each worker, then the median across workers. At least six groups are needed for the built-in median interval. An incomplete or invalid comparison has no implied numerical value.

The current scenario engine implements `elapsed_time`. Legacy scripts for overhead, quality, and performance use a separate methodology. Resource probes and quality metrics in those scripts do not establish support in the scenario engine. See the [benchmark guide](benchmarks/README.md) for commands, profile budgets, and artifact formats.

### Engineering checks

The [CI workflow](.github/workflows/ci.yml) defines pre-commit checks, a Python 3.9–3.12 test matrix with CPU PyTorch, and a wheel smoke test outside the source tree. The wheel test checks packaged benchmark configuration and an Isolation Forest save/load round trip. Real CUDA execution requires a separate hardware run.

| If you change… | Start with… |
| --- | --- |
| Registry, presets, dependency checks | [Factory tests](tests/registry_and_factory/) and [capability contracts](tests/contracts/test_capabilities_truthful.py) |
| Validation or calibration | [Validation rules](tests/utils/test_validation.py), [threshold calibration](tests/core/test_threshold_calibration.py), and [streaming lifecycle](tests/core/test_streaming_core.py) |
| Adapter templates or optional methods | [Adapter tests](tests/core/adapters/), [mixins](tests/core/test_mixins.py), and [backend error translation](tests/core/test_backend_boundary.py) |
| Detector behavior or persistence | [Common detector contract](tests/algos/test_common_contract.py), [domain tests](tests/algos/), and [serialization tests](tests/core/test_serialization.py) |
| Plotting or experiments | [Visualization tests](tests/viz/) and [benchmark tests](tests/benchmarks/) |

When adding a detector, select a lifecycle template, implement the backend and persistence hooks, declare validation rules and capabilities, then add the registry entry and any presets. Check score orientation, output alignment, threshold behavior, and round-trip consistency. For a benchmark comparison, supply a separate native implementation and a workload that defines exactly which observations and operations are comparable.
