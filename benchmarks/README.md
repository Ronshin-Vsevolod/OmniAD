# OmniAD benchmarks

The benchmark suite measures the cost of using OmniAD compared with independent implementations of the same anomaly detection tasks. It covers model fitting, label prediction, and incremental processing. The built-in scenarios verify that both implementations return the same labels for the same observations before comparing their execution times.

## Quick start

From the repository root, activate your Python environment and run:

```bash
python -m pip install -e '.[benchmarks]'
python -m benchmarks validate benchmarks/suites/tabular.yaml
python -m benchmarks plan benchmarks/suites/tabular.yaml
python -m benchmarks run benchmarks/suites/tabular.yaml --threads 1 --output results/demo
```

The tabular example requires only the base OmniAD dependencies and the `benchmarks` extra. It generates 5,000 rows with 20 features, fits an Isolation Forest with 100 trees on 3,500 training rows, and predicts labels for 1,500 test rows. Look for the `isolation-forest` scenario and the timing ratios for `fit` and `predict`. Prediction time covers the entire test partition.

| Command | Purpose |
| --- | --- |
| `validate` | Validate the YAML configuration without loading models. |
| `plan` | Expand scenarios and display the number of worker groups, trials, and warmup calls. |
| `run` | Load providers, check device availability, verify results, and collect measurements. |
| `report` | Generate reports from an existing run without executing models. |

After installation, the `omniad-bench` entry point is equivalent to `python -m benchmarks`.

## Experiment design

A YAML file defines a suite containing one or more scenarios. Each scenario specifies:

| Field | Responsibility |
| --- | --- |
| `dataset` | Provide data, train/test partitions, metadata, and provenance. |
| `subjects` | Construct independent implementations. Built-in A/B scenarios use a native `reference` and an OmniAD `candidate`. |
| `workload` | Define the user-facing operations, model preparation, and result semantics. |
| `compare` | Verify equivalent outputs. The built-in [comparator](providers/comparators.py) checks binary label validity, shapes, equality, and observation identities. |
| `measurement`, `metrics` | Select the measurement budget and requested metrics. The current engine implements `elapsed_time`. |

A successful comparison (`pass`) confirms the declared equivalence criterion on these data. Label agreement alone does not establish anomaly detection quality.

### Phases and model state

- **`fit`** starts with a fresh model and measures fitting, model-owned transformations, and required threshold calibration. The separate functional check verifies the fitted model by predicting on the test partition.
- **`predict`** starts with a fitted model and measures the production of final labels. Fitting performed to prepare inference is outside the timed interval.
- **`stream`** starts with a model fitted on the training partition. For every test event, the workload predicts a label before updating the model with `partial_fit`. One measurement covers the full test stream.

The `fresh_trial` policy prepares independent state for each trial. The LSTM and ConvAutoencoder prediction workloads declare `reuse_fitted_readonly`, which allows multiple read-only calls in one timed portion. The recorded duration is normalized by the number of calls.

The timer includes the execution of the declared operation and the production of its result. Setup, warmup, functional verification, and cleanup are excluded. For CUDA workloads, synchronization occurs before timing and after each call. Required host/device transfers remain within the user-facing operation.

## Built-in scenarios

All six built-in A/B scenarios use synthetic data with seed 42 and a 70% training split (rounded down). CPU is the default device.

| Suite | Task | Additional extras | Devices |
| --- | --- | --- | --- |
| [tabular.yaml](suites/tabular.yaml) | Tabular Isolation Forest | — | CPU |
| [text.yaml](suites/text.yaml) | TF-IDF + Isolation Forest on log strings | — | CPU |
| [streaming.yaml](suites/streaming.yaml) | HalfSpaceTrees, including a 360-event stream | `streaming` | CPU |
| [timeseries.yaml](suites/timeseries.yaml) | LSTM reconstruction, 10-step windows aligned to their final observation | `deep` | CPU, CUDA |
| [cv.yaml](suites/cv.yaml) | ConvAutoencoder on 32 × 32 images | `deep` | CPU, CUDA |
| [bert.yaml](suites/bert.yaml) | BERT embeddings + Isolation Forest | `deep,text`; pretrained `google-bert/bert-base-uncased` weights | CPU, CUDA for BERT |

The [A/A control](controls/isolation_forest_control.yaml) compares two independently constructed copies of the native Isolation Forest pipeline. The ratio's deviation from one helps assess timing variability for that particular task.

```bash
python -m pip install -e '.[benchmarks,streaming,deep,text]'

# A/B and A/A on the same CPU workload
python -m benchmarks run benchmarks/suites/tabular.yaml \
  benchmarks/controls/isolation_forest_control.yaml \
  --profile acceptance --device cpu --threads 1 --output results/cpu

# Check CUDA availability; run two scenarios that require no pretrained weights
python -c "import torch; print(torch.cuda.get_device_name(0))"
python -m benchmarks run benchmarks/suites/timeseries.yaml benchmarks/suites/cv.yaml \
  --profile acceptance --device cuda:0 --threads 1 --output results/gpu
```

CUDA requires a compatible PyTorch build. Use an explicit device index, such as `cuda:0`. Unsupported device requests do not fall back to CPU. The BERT pipeline keeps tokenization and Isolation Forest on the CPU. Cache the model and tokenizer before benchmarking. Model loading during `fit` remains part of the measured operation.

## Measurement profiles

A worker group is a separate Python process that executes both subjects. Groups run sequentially, and the order within paired rounds follows a reproducible, balanced schedule. The `--threads 1` option sets numerical-library thread limits through environment variables.

| Profile | Groups × rounds per phase | Minimum timed portion | Intended use |
| --- | ---: | ---: | --- |
| `pilot` | 2 × 3 | 0.1 ms | Local profile used by default in the six built-in suites |
| `quick` | 2 × 3 | 50 ms | Short checks of sufficiently long operations |
| `standard` | 3 × 5 | 200 ms | Default when the scenario omits `measurement` |
| `acceptance` | 10 × 10 | 1 ms | Paired results with a median confidence interval |
| `publication` | 5 × 10 | 500 ms | Longer timed portions; five groups cannot produce the built-in interval |

The CLI option `--profile` accepts built-in profile names and overrides the profile of every selected scenario. The local `pilot` profile is selected in YAML. A single `fresh_trial` call shorter than the minimum timed portion can result in an `inconclusive` series. Choose a suitable measurement budget or explicitly increase the workload.

For the `acceptance` profile, ten groups yield 100 pairs per phase but only ten group-level estimates. The symmetric distribution-free interval uses the second and ninth ordered group estimates, with nominal coverage of 97.8515625% under independent, identically distributed group estimates (for a continuous distribution). Interval width depends on observed variability.

## Run artifacts

Each run creates `<output>/<run_id>/`. The default output parent is `results/` in the working directory. Start with `reports/report.md`.

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Run identity, start/end times, and scenario statuses |
| `resolved_config.yaml`, `environment.json` | Expanded scenario definitions, package versions, hardware, thread settings, and Git information |
| `scenarios/*.json` | Functional verdicts, dataset and device evidence, raw durations, order, and call counts |
| `checkpoints/` | Intermediate worker records for diagnosing incomplete runs |
| `reports/summary.csv` | Status, median, and quartiles of time per call for each subject, in seconds |
| `reports/paired.csv` | Paired differences, ratios, interval bounds and coverage, and order-specific ratios |

To regenerate reports, supply the directory containing `manifest.json`:

```bash
python -m benchmarks report "results/demo/$RUN_ID"
```

Set `RUN_ID` to the run ID printed by the CLI before executing this command.

### Interpreting a report

1. Check for `completed` in the manifest and `status=ok`, `comparison=pass` in the summary. For CUDA, examine `actual_device` in functional metadata and `synchronization=per_call` in measurement records.
2. Use `median_candidate_reference_ratio` in `paired.csv`. Each round contributes the candidate/reference time ratio. The engine takes the median within each worker group and then across groups. A ratio of 1.08 means the candidate took 8% more time. Dividing the independently aggregated medians in the summary can produce a different quantity.
3. With at least six groups, examine `ratio_ci_low`, `ratio_ci_high`, and `ratio_ci_coverage`. An interval containing one leaves the direction of the timing difference uncertain. The quartiles in the summary describe observed variability.
4. Compare `reference_first_ratio` with `candidate_first_ratio` to identify possible order effects. A missing paired result requires inspecting the report's diagnostics. Incomplete measurements and failed comparisons cannot be interpreted as zero overhead.

For reproducible comparisons, retain complete run directories and the measured source revision. Record any uncommitted changes, especially when `git_dirty=true`. Keep CPU and GPU A/B estimates separate.

## Adding experiments

Copy a [working scenario](suites/tabular.yaml), change its name or parameters, and add a matrix at the scenario level (alongside `measurement`) to vary the dataset size:

```yaml
    matrix:
      parameters:
        dataset.params.n_samples: [1000, 5000, 10000]
      max_scenarios: 3
```

Run `plan` on the new file to see the expanded scenario names. Repeat `--scenario <resolved-name>` to select individual scenarios. The [example suite](example_suite.yaml) uses illustrative provider paths under `example_project` and is suitable for static validation and planning only.

For new workloads, see the [contracts](contracts.py) and [providers](providers/). Provider symbols are referenced as `module:attribute`. Run configurations from trusted sources because providers execute Python code.

### Implementation map

| Module | Responsibility |
| --- | --- |
| [config.py](config.py), [planning.py](planning.py) | YAML schema, profile resolution, matrix expansion, and static planning |
| [contracts.py](contracts.py), [providers/](providers/) | Dataset, subject, workload, and comparison contracts and implementations |
| [engine.py](engine.py), [scenario_worker.py](scenario_worker.py) | Isolated worker execution and functional verification |
| [measurement.py](measurement.py), [execution.py](execution.py) | Phase preparation, state policies, paired scheduling, warmup, and timing |
| [result_store.py](result_store.py), [metrics.py](metrics.py), [reporting.py](reporting.py) | Run persistence, metric availability, and offline report generation |

## Legacy benchmarks

The `overhead/`, `quality/`, and `performance/` entry points and their CSVs in `benchmarks/results/` belong to the previous methodology. Use the scenario-based CLI and preserve the complete run directories for new timing comparisons. Dedicated quality, resource, serialization, and ergonomics measurements are planned for the new engine.
