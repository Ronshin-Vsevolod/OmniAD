"""Integration tests for configured execution in separate worker processes."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks.cli import main
from benchmarks.config import Suite, SuiteSpec, resolve_suite
from benchmarks.engine import run_scenario, run_suite

_FIXTURES = "tests.benchmarks.fixtures_execution"


def _config() -> dict[str, Any]:
    return {
        "schema": "omniad-bench/v1",
        "suite": "execution-smoke",
        "measurement_profiles": {
            "smoke": {
                "extends": "quick",
                "worker_groups": 1,
                "trials_per_worker": 2,
                "min_batch_seconds": 1e-9,
            }
        },
        "scenarios": [
            {
                "name": "small-functional-case",
                "dataset": {
                    "provider": f"{_FIXTURES}:load_data",
                    "params": {"nested": {"modified": False}},
                },
                "subjects": {
                    "reference": {
                        "provider": f"{_FIXTURES}:SubjectFactory",
                        "params": {"offset": 0, "nested": {"modified": False}},
                    },
                    "candidate": {
                        "provider": f"{_FIXTURES}:make_subject",
                        "params": {
                            "offset": 0,
                            "seed": 7,
                            "nested": {"modified": False},
                        },
                    },
                },
                "workload": {
                    "provider": f"{_FIXTURES}:make_workload",
                    "params": {"nested": {"modified": False}},
                    "phases": {
                        "fit": {"state": "fresh_trial"},
                        "predict": {"state": "reuse_fitted_readonly"},
                    },
                },
                "compare": {"provider": f"{_FIXTURES}:compare_equal"},
                "measurement": "smoke",
            }
        ],
    }


def _suite(config: dict[str, Any] | None = None) -> Suite:
    document = _config() if config is None else config
    return resolve_suite(SuiteSpec.model_validate(document))


def test_full_scenario_runs_in_child_with_function_and_class_providers() -> None:
    scenario = _suite().scenarios[0]
    result = run_scenario(scenario)

    assert result.status == "completed", result.error
    assert result.worker_pid is not None and result.worker_pid != os.getpid()
    assert [(p.phase, p.role) for p in result.phases] == [
        ("fit", "reference"),
        ("fit", "candidate"),
        ("predict", "reference"),
        ("predict", "candidate"),
    ]
    assert all(p.status == "ok" for p in result.phases)
    assert [p.requested_state_policy for p in result.phases] == [
        "fresh_trial",
        "fresh_trial",
        "reuse_fitted_readonly",
        "reuse_fitted_readonly",
    ]
    assert all(c.status == "pass" for c in result.comparisons)
    assert all(p.semantics == "integer_values" for p in result.phases)
    assert len(result.measurements) == 2
    assert all(len(item.rounds) == 2 for item in result.measurements)
    assert all(
        observation.elapsed_seconds is not None and observation.calls >= 1
        for measured in result.measurements
        for round_ in measured.rounds
        for observation in round_.observations
    )


def test_execution_does_not_mutate_resolved_nested_scenario() -> None:
    scenario = _suite().scenarios[0]
    original = deepcopy(scenario.model_dump(mode="json"))

    first = run_scenario(scenario)
    second = run_scenario(scenario)

    assert first.status == second.status == "completed"
    assert scenario.model_dump(mode="json") == original
    assert first.worker_pid is not None and second.worker_pid is not None


def test_fresh_subject_for_each_phase_and_worker_globals_restart() -> None:
    config = _config()
    scenario = config["scenarios"][0]
    scenario["subjects"] = {"candidate": scenario["subjects"]["candidate"]}
    del scenario["compare"]
    scenario["workload"]["provider"] = f"{_FIXTURES}:IdentityWorkload"
    resolved = _suite(config).scenarios[0]

    first = run_scenario(resolved)
    second = run_scenario(resolved)

    assert [p.semantics for p in first.phases] == ["creation_1", "creation_2"]
    assert [p.semantics for p in second.phases] == ["creation_1", "creation_2"]
    assert first.status == second.status == "completed"


def test_class_comparator_and_class_workload_are_supported() -> None:
    config = _config()
    config["scenarios"][0]["compare"]["provider"] = f"{_FIXTURES}:EqualComparator"
    config["scenarios"][0]["workload"]["provider"] = f"{_FIXTURES}:Workload"

    result = run_scenario(_suite(config).scenarios[0])
    assert result.status == "completed", result.error
    assert all(item.status == "pass" for item in result.comparisons)


def test_nested_provider_attribute_is_resolved() -> None:
    config = _config()
    config["scenarios"][0]["workload"][
        "provider"
    ] = f"{_FIXTURES}:ProviderNamespace.workload_factory"

    result = run_scenario(_suite(config).scenarios[0])
    assert result.status == "completed", result.error


def test_invalid_workload_is_reported_without_fake_results() -> None:
    config = _config()
    config["scenarios"][0]["workload"]["provider"] = f"{_FIXTURES}:InvalidWorkload"

    result = run_scenario(_suite(config).scenarios[0])
    assert result.status == "failed"
    assert all(item.status == "failed" for item in result.phases)
    assert all("must implement" in (item.error or "") for item in result.phases)


def test_comparison_failure_is_not_reported_as_pass() -> None:
    config = _config()
    config["scenarios"][0]["subjects"]["candidate"]["params"]["offset"] = 1
    result = run_scenario(_suite(config).scenarios[0])
    assert result.status == "partial"
    assert [c.status for c in result.comparisons] == ["pass", "fail"]
    assert [item.phase for item in result.measurements] == ["fit"]


def test_worker_groups_are_independent_and_order_is_reproducible() -> None:
    config = _config()
    config["measurement_profiles"]["smoke"]["worker_groups"] = 2
    scenario = _suite(config).scenarios[0]

    first = run_scenario(scenario)
    second = run_scenario(scenario)

    assert first.status == second.status == "completed"
    assert len(first.worker_pids) == len(set(first.worker_pids)) == 2
    assert all(pid != os.getpid() for pid in first.worker_pids)
    assert len(first.measurements) == 4  # fit/predict in each worker group
    assert {(item.worker_group, item.phase) for item in first.measurements} == {
        (0, "fit"),
        (0, "predict"),
        (1, "fit"),
        (1, "predict"),
    }
    assert [
        (item.ordering_seed, [round_.order for round_ in item.rounds])
        for item in first.measurements
    ] == [
        (item.ordering_seed, [round_.order for round_ in item.rounds])
        for item in second.measurements
    ]
    assert all(item.comparable for item in first.measurements)


def test_failed_comparison_can_run_explicit_diagnostics() -> None:
    config = _config()
    scenario = config["scenarios"][0]
    scenario["subjects"]["candidate"]["params"]["offset"] = 1
    scenario["compare"]["on_failure"] = "allow_failed_comparison_for_diagnostics"

    result = run_scenario(_suite(config).scenarios[0])
    assert result.status == "partial"
    assert [item.phase for item in result.measurements] == ["fit", "predict"]
    assert [item.comparable for item in result.measurements] == [True, False]
    assert all(item.status == "ok" for item in result.measurements)


def test_workload_failure_is_reported_per_subject() -> None:
    config = _config()
    config["scenarios"][0]["workload"]["provider"] = f"{_FIXTURES}:BrokenWorkload"
    result = run_scenario(_suite(config).scenarios[0])
    assert result.status == "failed"
    assert len(result.phases) == 4
    assert all(p.status == "failed" for p in result.phases)
    assert all("expected fixture failure" in (p.error or "") for p in result.phases)
    assert all(c.status == "inconclusive" for c in result.comparisons)


def test_missing_provider_reports_import_error_without_fabricated_results() -> None:
    config = _config()
    config["scenarios"][0]["dataset"]["provider"] = "no_such_bench_package:load"
    result = run_scenario(_suite(config).scenarios[0])

    assert result.status == "failed"
    assert result.phases == ()
    assert result.worker_pid is None
    assert "ModuleNotFoundError" in (result.error or "")


def test_worker_timeout_is_failed_not_a_zero_measurement() -> None:
    config = _config()
    config["measurement_profiles"]["short"] = {
        "extends": "smoke",
        "max_case_duration_seconds": 0.05,
    }
    config["scenarios"][0]["measurement"] = "short"
    config["scenarios"][0]["dataset"]["provider"] = f"{_FIXTURES}:slow_data"
    result = run_scenario(_suite(config).scenarios[0])

    assert result.status == "failed"
    assert "max_case_duration_seconds" in (result.error or "")


def test_suite_launches_separate_processes_per_resolved_scenario() -> None:
    config = _config()
    extra = deepcopy(config["scenarios"][0])
    extra["name"] = "another-case"
    config["scenarios"].append(extra)
    results = run_suite(_suite(config))

    assert [r.name for r in results] == ["small-functional-case", "another-case"]
    assert all(r.status == "completed" for r in results)
    assert all(result.worker_pid != os.getpid() for result in results)


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_run_executes_yaml_and_reports_measurements(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    json_output: bool,
) -> None:
    source = tmp_path / "suite.yaml"
    source.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    runs = tmp_path / "runs"
    args = ["run", str(source), "--output", str(runs)]
    if json_output:
        args.append("--json")
    assert main(args) == 0
    captured = capsys.readouterr()
    output = captured.out
    assert "Running 1 benchmark scenarios..." in captured.err
    assert (
        "[1/1] small-functional-case: completed; 2/2 passed; elapsed_time=ok"
        in captured.err
    )
    (run_dir,) = runs.iterdir()
    assert (run_dir / "reports" / "report.md").is_file()
    if json_output:
        payload = json.loads(output)
        assert payload["mode"] == "timed_trials"
        assert payload["scenarios"][0]["status"] == "completed"
        assert Path(payload["run_dir"]) == run_dir
    else:
        assert "small-functional-case [completed]" in output
        assert "Median ms/call" in output
        assert "candidate/reference" in output
        assert str(run_dir / "reports" / "report.md") in output
        assert '"measurements"' not in output

    assert main(["run", str(source), "--scenario", "missing"]) == 2
    assert "Unknown resolved scenario" in capsys.readouterr().err
