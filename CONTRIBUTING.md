# Contributing to OmniAD

Use this guide when changing OmniAD or adding a detector. For a new adapter, start with
[Adding a new detector](#8-adding-a-new-detector). For changes shared by several adapters,
see [Extending existing components](#9-extending-existing-components).

The [README](README.md) covers first use. The [technical design document](TDD.md)
explains the architecture and public contracts.

## 1. Development environment

Run the commands below from the repository root. Use a Python version covered by
[CI](.github/workflows/ci.yml) (3.9–3.12). On Linux or macOS, create a virtual
environment and install the project in editable mode.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pre-commit install
```

The `dev` extra includes the benchmark dependencies, test tools and build tools.
Install the extras for the code you change. For example, use `".[dev,streaming]"`
for River or `".[dev,deep,text]"` for BERT.

To match the CPU dependencies of the CI test job, run the following in a fresh
virtual environment.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,viz,streaming,text]"
python -c "import river.anomaly"
python -c "from transformers import BertConfig, BertModel, BertTokenizer"
```

These import checks expose missing dependencies that would cause pytest to skip
tests. BERT tests may download model files on the first run, even with the `debug`
preset. Use a separate environment with CUDA-enabled PyTorch for GPU checks.

## 2. Code style and static analysis

Run `pre-commit run --all-files` to reproduce the quality job. Review any fixes,
stage the intended changes and rerun the hooks. The [hook configuration](.pre-commit-config.yaml)
pins Ruff and mypy in isolated environments. Versions installed in your virtual
environment can differ.

- Follow [pyproject.toml](pyproject.toml) for Ruff rules, import ordering and the
  88-character line limit. Ruff allows uppercase mathematical arguments and local
  variables through the `N803` and `N806` exceptions.
- Keep library code compatible with Python 3.9. Use `from __future__ import annotations`
  for annotations such as `int | None`. Postponement does not apply to expressions
  evaluated at runtime, including ordinary type alias assignments.
- Type library functions and methods, including return values. Strict mypy checks
  apply to OmniAD adapters even when mypy skips an external backend. The `tests.*`
  overrides relax selected checks for test code.
- Use `ClassVar` for class-level configuration. Keep `Any` near dynamic inputs and
  third-party interfaces. Prefer type narrowing to `cast`. If a suppression is
  necessary, scope it to the line and include the specific error code.

## 3. Naming conventions

| Item | Convention | Examples |
| --- | --- | --- |
| Classes | PascalCase with a role suffix or prefix where applicable | `BaseTorchAdapter`, `LSTMAdapter`, `ReconstructionMixin` |
| Modules, functions and methods | `snake_case` | `half_space_trees.py`, `predict_score` |
| Internal hooks and state | Leading underscore | `_fit_backend`, `_backend_model` |
| Public attributes learned during fitting | Trailing underscore | `threshold_`, `n_features_in_` |
| Constants and module-level registries | `UPPER_SNAKE_CASE`, with `_` for private names | `CAPABILITY_REGISTRY`, `_REGISTRY` |
| Capability identifiers and validation rules | Lowercase `snake_case` | `feature_importance`, `require_single_row` |
| Data and dimensions | `X` for a batch, `x` for one observation, `y` for targets, `n_` for counts | `fit(X, y)`, `partial_fit(x)`, `n_features` |

## 4. Documentation and docstrings

Write documentation, docstrings and comments in English. Use NumPy-style
docstrings for public classes, functions and methods. Document constructor
parameters on the class. Reuse inherited documentation when the contract is
unchanged. Document any change in accepted inputs, output alignment or errors.

Use `Parameters` and `Returns` for types, shapes and meaning. Include `Raises`
for errors callers can act on and `Examples` when a short call clarifies a choice.
This example shows how to document the alignment of scores with a 2D time series.

```python
def predict_score(self, X: Any) -> npt.NDArray[Any]:
    """Score the last observation in each complete window.

    Parameters
    ----------
    X : ndarray of shape (n_steps, n_features)
        Observations in chronological order.

    Returns
    -------
    scores : ndarray of shape (n_steps - window_size + 1,)
        Score i corresponds to input row i + window_size - 1.
        Larger scores indicate more anomalous observations.
    """
    ...
```

For internal hooks, explain assumptions a caller could miss, such as whether an
input is already validated or will be reused for calibration.

## 5. Parameter and preset conventions

Reuse a public name when its meaning matches an existing parameter. Translate
backend-specific names inside the adapter. For example, `HalfSpaceTreesAdapter`
passes `random_state` to River as `seed`. Preserve established constructor names
such as `n_trees` when modifying an existing adapter.

| Purpose | Names and usage |
| --- | --- |
| Calibration | `contamination` for the expected anomaly fraction, `threshold_strategy` for the calibration policy or fixed threshold |
| Execution | `random_state` (integer seed or `None`), `n_jobs`, `verbose`, `device` |
| Ensembles and windows | `n_estimators` for ensemble size, `window_size` with the unit and meaning documented for the algorithm |
| Training | `epochs`, `batch_size`, `learning_rate`, `hidden_dim`, optional `model_fn` |
| Scoring | `score_metric` for a metric name or callable, `target_cols` for optional target column indices |
| Composition | `detector` for the registered inner detector name, `detector_kwargs` for its optional arguments |
| Text | `model_name`, `max_length`, `pooling`, `chunking_strategy`, `save_weights`, `max_features`, `ngram_range` |

Declare user-facing parameters explicitly in `__init__`.
[Parameter inspection](omniad/utils/introspection.py) reads the concrete signature
and omits `**kwargs`. Check `describe(name, verbose=False).params` after changing
a signature. Choose defaults that let the factory construct a fresh instance for
`load()` without training data.

Keep backend-specific settings in `backend_options` where the template supports it.
Document which component receives them. For example, the Torch template forwards
`backend_options["optimizer_params"]` to Adam. Test that a new option reaches its
intended recipient.

### Configuration aliases

Define presets per algorithm in [omniad/presets.py](omniad/presets.py). Use `fast`
for a smaller workload, `accurate` for a configuration aimed at quality and `debug`
for a cheap working configuration. Add only presets that make sense for the detector.

Omitting `preset` uses constructor defaults. Explicit keyword arguments override
preset values. Test an override alongside a value inherited from the preset.
[`fast_kwargs`](tests/support.py) passes `contamination=0.1` and selects `debug`
when available. Keep this configuration usable for fitting, prediction and a
save/load round trip.

## 6. Exception handling and logging

Choose the exception by what the caller can correct. Import library exceptions
from [omniad.core.exceptions](omniad/core/exceptions.py).

| Situation | Exception |
| --- | --- |
| Invalid settings, unknown detector or unknown preset | `ConfigError` |
| Invalid input shape, content or format | `DataFormatError` |
| An operation needs a fitted model that is unavailable | `ModelNotFittedError` |
| A valid request requires an unsupported capability or incompatible streaming policy | `CapabilityError` |
| A required optional package cannot be imported | `ImportError` with the relevant extra |
| A third-party operation fails inside a protected call | `BackendError` raised by the boundary |

Preserve established exceptions when changing an existing API. For example,
`predict` raises `ValueError` when neither a calibrated nor an explicit threshold
is available. Test the exception type when it is part of the contract.

Keep input and configuration checks outside third-party calls. Check whether the
calling template already wraps the hook with [`backend_boundary`](omniad/utils/errors.py).
Use that context manager for an unprotected backend call or
`@backend_boundary_method("predict_map")` for a public method that calls a backend
directly. The boundary passes `AnomalyLibError` subclasses through and preserves
the original exception as `__cause__`. Avoid catching and wrapping it a second time.

Use `logger = logging.getLogger(__name__)` for library diagnostics. Log phase
summaries at `INFO` and details such as shapes or device selection at `DEBUG`.
Leave handler setup to [OmniAD logging](omniad/core/_logging.py). Avoid printing
from adapters or logging raw observations.

## 7. Implementation conventions

- **Lifecycle.** Override the narrowest hook offered by the [adapter template](omniad/core/adapters/).
  Leave validation, calibration and fitted-state changes to the public lifecycle.
  Scoring can run during calibration, before `_is_fitted` becomes true.
- **Inputs.** Declare rules in `get_validation_rules()`. If an incremental adapter
  adds normalization in `_validate`, apply equivalent normalization in `_validate_single`.
  Preserve caller-owned data and isolate any in-place backend transformations.
- **Scores.** Return a finite one-dimensional NumPy array with larger values for
  more anomalous observations. Check whether the template already inverts scores.
  For windowed output, test the observation corresponding to the first and last scores.
- **Calibration.** Use `_requires_training_scores()` before doing work solely for
  calibration. Reuse training representations within a fit. Keep temporary scores
  in `_cached_train_scores` so the core clears them even if fitting fails.
- **Streaming.** When a threshold needs a score, compute it before learning the
  observation. Share the prepared observation between scoring and updating.
  Test a sequence of updates against the native implementation.
- **Persistence.** Use `_save_backend` and `_load_backend` for backend-owned state.
  Add transient or separately saved attributes to `_serialization_exclude` on the
  class that owns them. The core combines exclusions across base classes. Verify
  that a fresh instance restores both predictions and any state needed to continue
  learning. See the [serialization protocol](TDD.md#6-serialization-protocol).

## 8. Adding a new detector

1. **Choose the input domain and template.** Place the module under
   `omniad/algos/<domain>/`. A streaming detector that accepts feature vectors
   belongs in `tabular`. Its incremental support is a capability.
2. **Define the class.** For the registry key `MyAlgo`, the factory looks for
   `MyAlgoAdapter` with that exact spelling. Declare the constructor, pass shared
   options to `super().__init__` and implement the hooks the template leaves open.
   Use the closest example below to check what the template already provides.
3. **Declare supported behavior.** Select validation rules and mixins. Check score
   direction, output alignment and persistence. Add an inexpensive `debug` preset
   if the default configuration is costly to test.
4. **Register the detector.** Add an entry to `_REGISTRY` in
   [omniad/registry.py](omniad/registry.py). Use an importable module path and
   set `requires` to `None` for a base installation or a list of extra names for
   optional dependencies.
5. **Check discovery and behavior.** Verify `list_detectors(domain=...)` and
   `describe(name, verbose=False)`. Run the shared contracts and add domain tests
   for the behavior specific to the adapter. Check discovery in a base environment
   if the adapter introduces an optional dependency. Run the
   [factory tests](tests/registry_and_factory/) for registry or preset changes.

### Reference implementations

| Starting point | What to look at |
| --- | --- |
| [Isolation Forest](omniad/algos/tabular/iforest.py) | `_backend_cls`, parameter forwarding and sparse input |
| [Half-Space Trees](omniad/algos/tabular/half_space_trees.py) | `_build_backend` and translation of the random seed |
| [LSTM](omniad/algos/timeseries/lstm.py) | Window preparation, training targets and score alignment |
| [Convolutional autoencoder](omniad/algos/cv/autoencoder.py) | Custom model construction and optional image operations |
| [TF-IDF](omniad/algos/text/tfidf.py) | Reusing a sparse representation and saving the inner detector |
| [BERT](omniad/algos/text/bert.py) | Transformer settings and composition with a tabular detector |

### Registry example

Add the following entry inside `_REGISTRY` for a module at
`omniad/algos/tabular/my_algo.py` with no optional dependencies.

```python
"MyAlgo": {
    "module": "omniad.algos.tabular.my_algo",
    "requires": None,
    "domain": "tabular",
},
```

Keep the registry importable without loading adapter modules. A domain query
must work even when a detector's backend is missing.

## 9. Extending existing components

| Change | Companion changes and checks |
| --- | --- |
| Optional backend | Declare the extra in [pyproject.toml](pyproject.toml), review the `all` extra and CI installation, map the group to its import name in `_DEPENDENCY_CHECKS` and list it in `requires`. Test both installed and missing cases. |
| New input domain | Add a train/test fixture in [tests/conftest.py](tests/conftest.py) and wire it into `all_domain_datasets`. Add a matching field to [`AllDomainDatasets`](tests/support.py) using the exact registry domain name. |
| New capability | Define the mixin and its `CAPABILITY_REGISTRY` entry in [mixins.py](omniad/core/mixins.py). Decide whether delegation preserves the result's meaning. Add a check under the same slug in [`CAPABILITY_CHECKS`](tests/contracts/capability_checks.py). |
| Inner detector for composition | Add built-in names to [`_TABULAR_DETECTORS`](omniad/utils/detectors.py) or use `register_tabular_detector` for runtime registration. Verify that `fit` and `predict_score` preserve the values of the 2D representation reused for calibration. Test supported sparse inputs as well. |
| Validation rule | In [validation.py](omniad/utils/validation.py), define its position relative to existing rules. For runtime extensions use `register_validation_rule` during configuration. Test rule order and invalid input. |
| Threshold strategy | Use [`register_threshold`](omniad/utils/thresholds.py) for extensions. A batch formula accepts scores and contamination. For online updates implement `ThresholdStrategy.fit` and `update` and check state after loading. |
| Score metric | Follow [metrics.py](omniad/core/metrics.py). Reduce only non-batch axes. Test output shape and, for tensor inputs, device placement. Keep the training loss independent of score selection. |

For custom [metrics](omniad/core/metrics.py), [threshold functions](omniad/utils/thresholds.py),
[pooling and chunking functions](omniad/utils/text.py), register a stable name
before saving and register the same function in the loading process. Test both
a successful round trip and rejection of an unregistered callable.

## 10. Testing guidelines

See the [test suite guide](tests/README.md) for run commands, the test layout and
common skip reasons.

Start with the smallest test that exercises the change. For a bug fix, reproduce
the failure before applying the fix. For a new detector, run the shared contracts
alongside its domain tests. For a tabular adapter, use the following command.

```bash
python -m pytest tests/algos/test_common_contract.py tests/contracts/ tests/algos/tabular/
```

- [Common contracts](tests/algos/test_common_contract.py) check score shape,
  length and finiteness, binary labels and score consistency after loading.
  [Capability tests](tests/contracts/test_capabilities_truthful.py) exercise
  each advertised operation. Both discover detectors through the registry.
- Add targeted tests in `tests/algos/<domain>/test_<module>.py`. Compare against
  an independent backend with matching parameters and seed where possible.
  For example, [Isolation Forest](tests/algos/tabular/test_iforest.py) checks
  scores against the negative of scikit-learn's `decision_function`. For neural
  models, check properties such as loss reduction and output alignment.
- Reuse [fixtures](tests/conftest.py) and [test doubles](tests/doubles.py).
  Parametrizing by `algo_name` enables automatic dependency checks. For a fixed
  name, call [`require_algo`](tests/support.py). Use `pytest.importorskip` when
  a test module needs an optional package during collection.
- Mark expensive tests with `@pytest.mark.slow`. They run by default.
  `-m "not slow"` shortens a local run but does not guarantee offline execution.
  For Torch determinism checks, request the `deterministic_mode` fixture **and**
  apply `@pytest.mark.deterministic`. Set the random seed separately.

## 11. Benchmark development

Add new comparisons to the scenario engine. Put built-in suite definitions in
[benchmarks/suites/](benchmarks/suites/) and control experiments in
[benchmarks/controls/](benchmarks/controls/). Use the [benchmark guide](benchmarks/README.md)
for configuration, execution and report interpretation.

- Build the native reference independently of the OmniAD adapter. Match the data
  split, parameters, device, observation order and measured operations. Check
  output equivalence before interpreting timing differences.
- Give independent fits and mutable streams fresh state. Reuse fitted state for
  prediction only when the operation leaves it unchanged.
- Run `validate` and `plan` on changed suites. When adding or moving YAML files,
  review [acceptance tests](tests/benchmarks/test_acceptance.py), package data in
  [pyproject.toml](pyproject.toml) and the [wheel smoke test](.github/workflows/ci.yml).
  Run `python -m pytest tests/benchmarks/` for benchmark changes.

## 12. Pre-submission checklist

Run the quality checks and test suite from the repository root.

```bash
pre-commit run --all-files
python -m pytest tests/ --cov=omniad --cov-report=xml --durations=20
```

- [ ] Review automatic fixes and check the final diff for unrelated changes.
- [ ] Cover changed behavior and review each skip reason. Confirm that the tests
      for the affected backend actually ran.
- [ ] Check Python 3.9 compatibility and the results of the CI test matrix.
- [ ] For optional dependencies, verify that a base installation still imports
      `omniad` and lists detectors without those packages.
- [ ] For changes to fitted state, load a saved model into a fresh instance and
      compare scores, thresholds and any supported subsequent updates.
- [ ] For packaging or resource changes, run `python -m build --wheel`. Install
      the wheel in a clean environment and run the CI smoke check from outside
      the source tree so local files cannot hide missing package data.
- [ ] For CUDA changes, run the relevant tests on hardware or record which checks
      remain unverified. The CI test matrix uses CPU PyTorch.
- [ ] Update the documentation affected by the change and report any checks
      you could not run.
