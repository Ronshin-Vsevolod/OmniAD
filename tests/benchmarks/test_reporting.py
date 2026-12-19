"""Test metric assessment and reporting independently of measured wall time.

Reuse the resolved configuration from test_engine but construct the raw
engine.ScenarioExecution and measurement observations with known durations.
Persist them through RunStore and exercise the actual offline report path
to check aggregation, comparison eligibility and validation at the file
boundary without launching model workers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from benchmarks.config import MetricSpec, Scenario
from benchmarks.engine import (
    ComparisonExecution,
    DatasetExecution,
    PhaseExecution,
    ScenarioExecution,
)
from benchmarks.measurement import PhaseMeasurement, TimedObservation, TrialRound
from benchmarks.metrics import complete_timing_group, metric_availability
from benchmarks.reporting import _median_interval, generate_report
from benchmarks.result_store import RunStore, ScenarioRecord
from tests.benchmarks.test_engine import _config, _suite


def _case() -> tuple[Scenario, ScenarioExecution]:
    config = _config()
    config["measurement_profiles"]["smoke"]["worker_groups"] = 2
    config["scenarios"][0]["workload"]["phases"] = {"fit": {"state": "fresh_trial"}}
    scenario = _suite(config).scenarios[0]
    measurements: list[PhaseMeasurement] = []
    for group, samples in enumerate(
        (((1.0, 2.0), (3.0, 6.0)), ((2.0, 6.0), (6.0, 18.0)))
    ):
        rounds = []
        for index, (reference, candidate) in enumerate(samples):
            values = {"reference": reference, "candidate": candidate}
            order = (
                ("reference", "candidate") if index == 0 else ("candidate", "reference")
            )
            rounds.append(
                TrialRound(
                    trial=index,
                    order=order,
                    status="ok",
                    observations=tuple(
                        TimedObservation(
                            role=role,
                            order_index=position,
                            state_policy="fresh_trial",
                            seed=None,
                            status="ok",
                            elapsed_seconds=values[role],
                            calls=1,
                        )
                        for position, role in enumerate(order)
                    ),
                )
            )
        measurements.append(
            PhaseMeasurement(
                phase="fit",
                worker_group=group,
                worker_pid=100 + group,
                state_policy="fresh_trial",
                ordering_seed=1,
                status="ok",
                comparable=True,
                rounds=tuple(rounds),
            )
        )
    result = ScenarioExecution(
        name=scenario.name,
        status="completed",
        worker_pid=100,
        worker_pids=(100, 101),
        measurements=tuple(measurements),
        datasets=tuple(
            DatasetExecution(
                worker_group=group,
                metadata={"dataset_id": "test", "version": "1"},
                splits=("train", "test"),
                targets=(),
            )
            for group in range(2)
        ),
        comparisons=tuple(
            ComparisonExecution(
                phase="fit",
                candidate="candidate",
                worker_group=group,
                status="pass",
            )
            for group in range(2)
        ),
    )
    return scenario, result


def _report(
    tmp_path: Path,
    scenario: Scenario,
    result: ScenarioExecution,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setattr("benchmarks.result_store.capture_environment", lambda: {})
    suite = _suite().model_copy(update={"scenarios": (scenario,)})
    store = RunStore(tmp_path, suite)
    store.save(
        0,
        ScenarioRecord(
            execution=result,
            metrics=metric_availability(scenario, result),
        ),
    )
    store.finish()
    return generate_report(store.directory)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def test_offline_report_preserves_execution_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    metadata = {
        "actual_device": "cuda:0",
        "placement": {
            "hybrid_model": True,
            "components": {
                "representation": {
                    "device": "cuda:0",
                    "evidence": "all_parameters_and_buffers",
                },
                "detector": {"device": "cpu", "evidence": "workload_contract"},
            },
        },
        "precision": {
            "parameter_dtypes": ["torch.float32"],
            "buffer_dtypes": ["torch.int64"],
            "cuda_backend_settings": {"optional_setting": None},
        },
    }
    result = result.model_copy(
        update={
            "phases": (
                PhaseExecution(
                    role="reference",
                    phase="fit",
                    requested_state_policy="fresh_trial",
                    status="ok",
                    metadata=metadata,
                ),
            ),
        }
    )
    report = _report(tmp_path, scenario, result, monkeypatch)
    raw = report.parent.parent / "scenarios" / "0000.json"
    saved = json.loads(raw.read_text(encoding="utf-8"))
    assert saved["execution"]["phases"][0]["metadata"] == metadata
    content = report.read_text(encoding="utf-8")
    assert '"hybrid_model": true' in content
    assert '"parameter_dtypes": ["torch.float32"]' in content
    assert '"optional_setting": null' in content


def test_worker_level_medians_and_paired_ratios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    report = _report(tmp_path, scenario, result, monkeypatch)
    summary = {row["role"]: row for row in _rows(report.parent / "summary.csv")}
    reference = summary["reference"]
    assert float(reference["median_seconds_per_call"]) == 3.0
    assert float(reference["q1_seconds_per_call"]) == 2.5
    assert float(reference["q3_seconds_per_call"]) == 3.5
    assert float(summary["candidate"]["median_seconds_per_call"]) == 8.0
    paired = _rows(report.parent / "paired.csv")
    assert len(paired) == 1
    assert float(paired[0]["median_difference_seconds"]) == 5.0
    assert float(paired[0]["median_candidate_reference_ratio"]) == 2.5
    assert paired[0]["pairs"] == "4"
    assert paired[0]["workers"] == "2"
    assert paired[0]["ratio_ci_low"] == ""
    assert paired[0]["ratio_ci_high"] == ""
    assert float(paired[0]["reference_first_ratio"]) == 2.5
    assert float(paired[0]["candidate_first_ratio"]) == 2.5


def test_partial_scenario_preserves_complete_phase_ratios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    scenario = scenario.model_copy(
        update={
            "workload": scenario.workload.model_copy(
                update={
                    "phases": {
                        **scenario.workload.phases,
                        "predict": scenario.workload.phases["fit"],
                    },
                }
            ),
        }
    )
    result = result.model_copy(
        update={
            "status": "partial",
            "comparisons": (
                *result.comparisons,
                *(
                    item.model_copy(update={"phase": "predict"})
                    for item in result.comparisons
                ),
            ),
        }
    )
    report = _report(tmp_path, scenario, result, monkeypatch)
    assert [row["phase"] for row in _rows(report.parent / "paired.csv")] == ["fit"]
    assert "the scenario remains partial" in report.read_text()
    assert all(
        row["status"] == "inconclusive"
        for row in _rows(report.parent / "summary.csv")
        if row["phase"] == "predict"
    )


def test_worker_median_interval_respects_independent_sample_size() -> None:
    assert _median_interval([1.0] * 5) == (None, None, None)
    assert _median_interval([1.0] * 6) == (1.0, 1.0, 0.96875)
    low, high, coverage = _median_interval([float(i) for i in range(10)])
    assert (low, high) == (1.0, 8.0)
    assert coverage == pytest.approx(1 - 22 / 1024)


@pytest.mark.parametrize(
    "update",
    [
        {"elapsed_seconds": 0.0},
        {"elapsed_seconds": float("nan")},
        {"elapsed_seconds": None},
        {"calls": 0},
        {"calls": 2},
        {"order_index": 5},
        {"role": "unknown"},
        {"state_policy": "cumulative"},
    ],
)
def test_invalid_observation_cannot_be_a_complete_group(
    update: dict[str, object],
) -> None:
    scenario, result = _case()
    group = result.measurements[0]
    round_ = group.rounds[0]
    invalid = round_.observations[0].model_copy(update=update)
    changed_round = round_.model_copy(
        update={"observations": (invalid, *round_.observations[1:])}
    )
    changed_group = group.model_copy(
        update={"rounds": (changed_round, group.rounds[1])}
    )
    assert not complete_timing_group(scenario, changed_group)
    changed_result = result.model_copy(
        update={"measurements": (changed_group, result.measurements[1])}
    )
    assert metric_availability(scenario, changed_result)[0].status == "inconclusive"


def test_each_group_is_assessed_once_per_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    checked: list[int] = []

    def counted(scenario: Scenario, group: PhaseMeasurement) -> bool:
        checked.append(group.worker_group)
        return complete_timing_group(scenario, group)

    monkeypatch.setattr("benchmarks.metrics.complete_timing_group", counted)
    report = _report(tmp_path, scenario, result, monkeypatch)
    # One assessment when assembling the record, one at the file boundary.
    # Neither role summaries nor paired ratios repeat the group validation.
    assert checked == [0, 1, 0, 1]
    assert len(_rows(report.parent / "paired.csv")) == 1


def test_offline_report_reassesses_inconsistent_saved_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    report = _report(tmp_path, scenario, result, monkeypatch)
    run_dir = report.parent.parent
    raw = run_dir / "scenarios" / "0000.json"
    document = json.loads(raw.read_text())
    rounds = document["execution"]["measurements"][0]["rounds"]
    rounds[1]["trial"] = rounds[0]["trial"]
    raw.write_text(json.dumps(document), encoding="utf-8")
    original = raw.read_bytes()

    generate_report(run_dir)

    assert raw.read_bytes() == original
    assert _rows(report.parent / "paired.csv") == []
    assert all(
        row["status"] == "inconclusive" for row in _rows(report.parent / "summary.csv")
    )
    assert "stored elapsed_time status is ok" in report.read_text()


def test_duplicate_round_is_not_complete() -> None:
    scenario, result = _case()
    group = result.measurements[0]
    repeated = group.model_copy(update={"rounds": (group.rounds[0], group.rounds[0])})
    assert not complete_timing_group(scenario, repeated)


def test_dataset_snapshot_mismatch_disables_ratios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    different = result.datasets[1].model_copy(
        update={"metadata": {"dataset_id": "test", "version": "2"}}
    )
    result = result.model_copy(update={"datasets": (result.datasets[0], different)})
    report = _report(tmp_path, scenario, result, monkeypatch)
    assert _rows(report.parent / "paired.csv") == []
    assert "dataset provenance is missing or inconsistent" in report.read_text()


def test_unrecognized_timing_parameters_disable_ratios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario, result = _case()
    scenario = scenario.model_copy(
        update={"metrics": [MetricSpec(name="elapsed_time", params={"unknown": True})]}
    )
    report = _report(tmp_path, scenario, result, monkeypatch)
    assert _rows(report.parent / "paired.csv") == []
    assert "Metric elapsed_time: unsupported" in report.read_text()
