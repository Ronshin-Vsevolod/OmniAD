"""Compose built-in scenarios without changing the mathematical tasks."""

from pathlib import Path

import pytest

from benchmarks.config import ConfigError, load_suite

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
SUITES = ROOT / "suites"


def test_acceptance_composition_preserves_tasks() -> None:
    paths = sorted(SUITES.glob("*.yaml"))
    suite = load_suite(
        *paths,
        ROOT / "controls" / "isolation_forest_control.yaml",
        profile="acceptance",
    )
    cases = {case.name: case for case in suite.scenarios}
    assert len(cases) == len(suite.scenarios) == 7
    for path in paths:
        for original in load_suite(path).scenarios:
            case = cases[original.name]
            assert case.dataset == original.dataset
            assert case.device == original.device
            assert case.subjects == original.subjects
            assert case.workload == original.workload
            assert case.compare == original.compare
            assert case.metrics == original.metrics
            assert case.measurement.worker_groups == 10
            assert case.measurement.trials_per_worker == 10
    control = cases["isolation-forest-aa-control"]
    assert control.subjects["candidate"] == control.subjects["reference"]
    assert (
        control.subjects["reference"]
        == (cases["isolation-forest"].subjects["reference"])
    )
    assert control.dataset == cases["isolation-forest"].dataset
    assert control.workload == cases["isolation-forest"].workload


def test_bert_uses_shared_model_identifier() -> None:
    case = load_suite(SUITES / "bert.yaml").scenarios[0]
    representation = case.subjects["reference"].params["representation"]
    reference = representation["params"]["model_name"]
    candidate = case.subjects["candidate"].params["model_params"]["model_name"]
    assert reference == candidate == "google-bert/bert-base-uncased"


def test_combined_suite_rejects_duplicate_scenarios() -> None:
    path = SUITES / "tabular.yaml"
    with pytest.raises(ConfigError, match="scenario names must be unique"):
        load_suite(path, path)


def test_combined_suite_requires_paths_and_known_profile() -> None:
    with pytest.raises(ConfigError, match="At least one suite"):
        load_suite()
    with pytest.raises(ConfigError, match="Unknown built-in measurement profile"):
        load_suite(SUITES / "tabular.yaml", profile="missing")


def test_fast_torch_suites() -> None:
    suite = load_suite(
        SUITES / "timeseries.yaml", SUITES / "cv.yaml", profile="acceptance"
    )
    assert len(suite.scenarios) == 2
    for case in suite.scenarios:
        assert case.workload.phases["fit"].state == "fresh_trial"
        assert case.workload.phases["predict"].state == "reuse_fitted_readonly"
        assert case.workload.provider.endswith(":TorchReconstructionWorkload")
