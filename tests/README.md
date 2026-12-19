# OmniAD tests

Set up the development environment from the repository root. The `dev` extra
installs pytest and the benchmark dependencies. Follow the
[development setup](../CONTRIBUTING.md#1-development-environment) for the
optional backends used in CI.

## Run tests

```bash
python -m pytest tests/ -rs
python -m pytest tests/algos/tabular/test_iforest.py -k parity
python -m pytest tests/ -m "not slow"
```

The first command runs the suite, including `slow` tests, and prints skip
reasons. The second selects the Isolation Forest parity check. The third
omits tests marked `slow`. BERT tests can still download model files when the
local cache is empty, including tests that use the `debug` preset.

## Find the right tests

| Location | What it covers |
| --- | --- |
| [`algos/test_common_contract.py`](algos/test_common_contract.py) | Score shape and finiteness, binary labels and score consistency after save/load across registered detectors |
| [`algos/<domain>/`](algos/) | Algorithm-specific behavior, including backend parity and output alignment |
| [`contracts/`](contracts/) | Whether detectors implement the capabilities they advertise |
| [`core/`](core/) | Shared detector lifecycle, adapter templates, thresholds and serialization |
| [`registry_and_factory/`](registry_and_factory/), [`test_registry.py`](test_registry.py), [`test_discoverability.py`](test_discoverability.py) | Registry metadata, factory resolution, presets and discovery |
| [`utils/`](utils/), [`viz/`](viz/) | Utilities such as validation and threshold strategies, plus visualization |
| [`benchmarks/`](benchmarks/) | Benchmark configuration, execution, comparisons and reports |

Shared datasets and fixtures live in [`conftest.py`](conftest.py). Helpers for
selecting detector settings and checking optional dependencies live in
[`support.py`](support.py). Lightweight detector implementations for tests
live in [`doubles.py`](doubles.py).

## Check skips

A run with only `dev` installed can skip tests that require optional backends.
Read the reason from `-rs` and rerun with the relevant extra when your change
affects that backend.

The CI test matrix uses CPU PyTorch. To check actual CUDA execution, use
CUDA-enabled PyTorch on a machine with an available GPU and run the following
command. The BERT case also needs the `text` extra and builds a small local model for the test.

```bash
python -m pytest tests/benchmarks/test_gpu.py::test_real_cuda_pipeline -rs
```
