"""Integration tests for persistent execution and offline reporting.

Reuse the scenarios and providers from test_engine and fixtures_execution.
Run them through result_store.execute_run() rather than the in-memory engine
API to verify checkpoint recovery, provenance, metric status persistence,
immutability of finalized records and repeatable offline reports.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from benchmarks.cli import main
from benchmarks.config import MetricSpec, Scenario
from benchmarks.engine import ScenarioExecution
from benchmarks.metrics import MetricAvailability, build_metric_registry
from benchmarks.reporting import generate_report
from benchmarks.result_store import RunStore, execute_run, load_run, scenario_path
from tests.benchmarks.test_engine import _FIXTURES, _config, _suite


def test_saved_run_and_repeatable_offline_report(tmp_path: Path) -> None:
    suite = _suite()
    run_dir, results = execute_run(suite, tmp_path)
    manifest, resolved, records = load_run(run_dir)
    assert manifest.status == "completed"
    assert resolved == suite
    record = records[0]
    assert record is not None
    assert record.execution == results[0]
    assert record.execution.datasets[0].metadata["split_protocol"] == "fixed"
    assert record.execution.datasets[0].splits == ("train", "test")
    assert all(phase.metadata == {"device": "cpu"} for phase in record.execution.phases)
    raw = scenario_path(run_dir, 0)
    originals = {
        path: path.read_bytes()
        for path in (
            raw,
            run_dir / "manifest.json",
            run_dir / "environment.json",
            run_dir / "resolved_config.yaml",
        )
    }
    report = generate_report(run_dir)
    first = report.read_bytes()
    assert b'{"device": "cpu"}' in first
    assert main(["report", str(run_dir)]) == 0
    assert report.read_bytes() == first
    assert all(path.read_bytes() == content for path, content in originals.items())
    with (run_dir / "reports" / "summary.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 4
    assert all(row["status"] == "ok" for row in rows)
    assert all(row["observations"] == "2" for row in rows)
    assert all(row["q1_seconds_per_call"] == "" for row in rows)
    with (run_dir / "reports" / "paired.csv").open(newline="") as source:
        assert len(list(csv.DictReader(source))) == 2


def test_diagnostics_do_not_produce_failed_comparison_ratios(tmp_path: Path) -> None:
    config = _config()
    scenario = config["scenarios"][0]
    scenario["subjects"]["candidate"]["params"]["offset"] = 1
    scenario["compare"]["on_failure"] = "allow_failed_comparison_for_diagnostics"
    scenario["metrics"] = ["elapsed_time", "average_precision"]
    run_dir, results = execute_run(_suite(config), tmp_path)
    assert results[0].status == "partial"
    _, _, records = load_run(run_dir)
    assert records[0] is not None
    metrics = {item.name: item.status for item in records[0].metrics}
    assert metrics["average_precision"] == "unsupported"
    report = generate_report(run_dir).read_text(encoding="utf-8")
    assert "Not publishable as an A/B comparison" in report
    with (run_dir / "reports" / "paired.csv").open(newline="") as source:
        assert list(csv.DictReader(source)) == []


@pytest.mark.parametrize("workload", ["ExitAfterFirstTrial", "TimeoutAfterFirstTrial"])
def test_worker_interruption_keeps_completed_observation(
    tmp_path: Path,
    workload: str,
) -> None:
    config = _config()
    scenario = config["scenarios"][0]
    scenario["subjects"] = {"candidate": scenario["subjects"]["candidate"]}
    del scenario["compare"]
    scenario["workload"]["phases"] = {"fit": {"state": "fresh_trial"}}
    scenario["workload"]["provider"] = f"{_FIXTURES}:{workload}"
    config["measurement_profiles"]["smoke"]["max_case_duration_seconds"] = 5.0
    run_dir, results = execute_run(_suite(config), tmp_path)
    result = results[0]
    assert result.status == "failed"
    assert result.error
    assert len(result.measurements) == 1
    measurement = result.measurements[0]
    assert not measurement.comparable
    assert len(measurement.rounds) == 1
    observation = measurement.rounds[0].observations[0]
    assert observation.status == "ok"
    assert observation.elapsed_seconds is not None
    assert observation.calls == 1
    _, _, records = load_run(run_dir)
    assert records[0] is not None
    assert records[0].execution == result
    assert generate_report(run_dir).is_file()


def test_pending_manifest_can_be_reported_without_running_providers(
    tmp_path: Path,
) -> None:
    config = _config()
    config["scenarios"][0]["dataset"]["provider"] = "missing_module:load"
    store = RunStore(tmp_path, _suite(config))
    assert "Pending/interrupted" in generate_report(store.directory).read_text()
    manifest, _, records = load_run(store.directory)
    assert manifest.status == "pending"
    assert records == (None,)


def test_records_are_not_overwritten(tmp_path: Path) -> None:
    suite = _suite()
    run_dir, _ = execute_run(suite, tmp_path)
    _, _, records = load_run(run_dir)
    record = records[0]
    assert record is not None
    store = RunStore(tmp_path, suite)
    store.save(0, record)
    path = scenario_path(store.directory, 0)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="must not be overwritten"):
        store.save(0, record)
    assert path.read_bytes() == original


def test_failed_provider_has_no_fabricated_timing(tmp_path: Path) -> None:
    config = _config()
    config["scenarios"][0]["dataset"]["provider"] = "missing_module:load"
    run_dir, results = execute_run(_suite(config), tmp_path)
    assert results[0].status == "failed"
    generate_report(run_dir)
    with (run_dir / "reports" / "summary.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert rows and all(row["status"] == "failed" for row in rows)
    assert all(row["median_seconds_per_call"] == "" for row in rows)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"


def test_external_metric_handler_and_offline_report(tmp_path: Path) -> None:
    config = _config()
    config["scenarios"][0]["metrics"] = [
        {"name": "custom", "when": "fixture", "params": {"flag": True}},
        "unknown",
        "broken",
    ]

    def custom(
        request: MetricSpec,
        scenario: Scenario,
        result: ScenarioExecution,
    ) -> MetricAvailability:
        assert request.when == "fixture"
        assert request.params == {"flag": True}
        assert scenario.name == result.name
        # Accidental mutation by a custom handler must not change the stored
        # scenario or the original measurements of another handler.
        result.datasets[0].metadata["version"] = "corrupted"
        scenario.dataset.params["nested"]["modified"] = True
        request.params["flag"] = False
        return MetricAvailability(name=request.name, status="not_applicable")

    def broken(
        request: MetricSpec,
        scenario: Scenario,
        result: ScenarioExecution,
    ) -> MetricAvailability:
        raise RuntimeError("metric failure")

    run_dir, _ = execute_run(
        _suite(config),
        tmp_path,
        metric_handlers={"custom": custom, "broken": broken},
    )
    _, resolved, records = load_run(run_dir)
    record = records[0]
    assert record is not None
    assert record.execution.datasets[0].metadata["version"] == "v1"
    assert resolved.scenarios[0].dataset.params["nested"]["modified"] is False
    statuses = {metric.name: metric.status for metric in record.metrics}
    assert statuses == {
        "custom": "not_applicable",
        "unknown": "unsupported",
        "broken": "failed",
        "elapsed_time": "ok",
    }
    assert "Metric custom: not_applicable" in generate_report(run_dir).read_text()
    with pytest.raises(ValueError, match="Cannot override"):
        build_metric_registry({"elapsed_time": custom})


def test_disabled_timing_is_not_requested(tmp_path: Path) -> None:
    config = _config()
    config["measurement_profiles"]["smoke"]["timing"] = False
    run_dir, _ = execute_run(_suite(config), tmp_path)
    _, _, records = load_run(run_dir)
    record = records[0]
    assert record is not None
    assert not record.execution.measurements
    assert {metric.name: metric.status for metric in record.metrics} == {
        "elapsed_time": "not_requested",
    }
