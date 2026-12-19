"""Static YAML, scenario expansion and execution-plan contract tests."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from benchmarks.cli import main
from benchmarks.config import (
    SCHEMA_VERSION,
    ConfigError,
    ProfileOverride,
    SuiteSpec,
    builtin_profiles,
    load_suite,
    resolve_suite,
)
from benchmarks.planning import format_plan, plan_suite


def _suite_dict() -> dict[str, Any]:
    return {
        "schema": "omniad-bench/v1",
        "suite": "independent-pipelines",
        "measurement_profiles": {
            "fast": {"extends": "quick", "trials_per_worker": 4},
        },
        "scenarios": [
            {
                "name": "text-detection",
                "description": "Independent text pipelines",
                "dataset": {
                    "provider": "uninstalled_package.data:load_documents",
                    "params": {"name": "toy", "seed": 42},
                },
                "subjects": {
                    "reference": {
                        "provider": "native_subjects:make_native",
                        "params": {"seed": 42},
                    },
                    "candidate": {
                        "provider": "omni_subjects:make_omniad",
                        "params": {"seed": 42},
                    },
                },
                "workload": {
                    "provider": "example_workloads:batch_detection",
                    "params": {"inference_batch_size": 1},
                    "phases": {
                        "fit": {"state": "fresh_trial", "measure": True},
                        "predict": {
                            "state": "reuse_fitted_readonly",
                            "measure": True,
                        },
                    },
                },
                "compare": {
                    "provider": "example_comparators:labels_equal",
                    "on_failure": "invalidate_comparison",
                },
                "metrics": [
                    "elapsed_time",
                    {
                        "name": "average_precision",
                        "when": "scores_and_binary_labels_available",
                    },
                ],
                "matrix": {
                    "parameters": {
                        "workload.params.inference_batch_size": [1, 64, 256],
                    },
                    "max_scenarios": 12,
                },
                "measurement": "fast",
                "results": {"retain_raw": True},
            },
        ],
    }


def _write_suite(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_load_resolves_profiles_and_matrix_without_importing_providers(
    tmp_path: Path,
) -> None:
    suite = load_suite(_write_suite(tmp_path, _suite_dict()))

    assert suite.name == "independent-pipelines"
    assert len(suite.scenarios) == 3
    assert [
        item.workload.params["inference_batch_size"] for item in suite.scenarios
    ] == [1, 64, 256]
    assert len({item.name for item in suite.scenarios}) == 3
    assert all(item.source_name == "text-detection" for item in suite.scenarios)
    assert all(item.measurement.trials_per_worker == 4 for item in suite.scenarios)
    assert all(item.measurement.worker_groups == 2 for item in suite.scenarios)
    assert suite.scenarios[0].dataset.provider.startswith("uninstalled_package")
    assert suite.scenarios[0].workload.phases["predict"].state == (
        "reuse_fitted_readonly"
    )
    resolved = suite.model_dump(mode="json")
    assert all("matrix" not in scenario for scenario in resolved["scenarios"])


def test_plan_counts_requested_trials_without_executing_models(tmp_path: Path) -> None:
    suite = load_suite(_write_suite(tmp_path, _suite_dict()))
    plan = plan_suite(suite)

    assert len(plan.scenarios) == 3
    assert plan.total_timed_trials == 3 * 2 * 2 * 2 * 4
    assert plan.total_warmup_calls == 3 * 2 * 2
    assert all(case.max_case_duration_seconds == 120.0 for case in plan.scenarios)
    assert "Static plan only" in format_plan(plan)


def test_profile_inheritance_is_transitive(tmp_path: Path) -> None:
    config = _suite_dict()
    config["measurement_profiles"]["based_on_fast"] = {
        "extends": "fast",
        "cleanup": "between_trials",
        "max_case_duration_seconds": 60.0,
    }
    config["scenarios"][0]["measurement"] = "based_on_fast"
    suite = load_suite(_write_suite(tmp_path, config))
    profile = suite.scenarios[0].measurement
    assert profile.worker_groups == 2
    assert profile.trials_per_worker == 4
    assert profile.cleanup == "between_trials"
    assert profile.max_case_duration_seconds == 60.0


@pytest.mark.parametrize(
    "invalid",
    [
        {"measurement_profiles": {"fast": {"extends": "missing"}}},
        {
            "measurement_profiles": {
                "fast": {"extends": "loop"},
                "loop": {"extends": "fast"},
            }
        },
        {"measurement_profiles": {"standard": {"worker_groups": 7}}},
        {"measurement_profiles": {"fast": {"worker_groups": 0}}},
        {"measurement_profiles": {"fast": {"worker_groups": None}}},
        {"measurement_profiles": {"fast": {"trials_per_worker": "5"}}},
        {"measurement_profiles": {"fast": {"invalid_field": 10}}},
    ],
)
def test_invalid_measurement_profiles_are_rejected(
    tmp_path: Path, invalid: dict[str, Any]
) -> None:
    config = _suite_dict()
    config.update(invalid)
    with pytest.raises((ValidationError, ConfigError)):
        load_suite(_write_suite(tmp_path, config))


@pytest.mark.parametrize(
    "path",
    [
        "workload.params.unknown",
        "workload.phases.predict.state",
        "dataset.provider",
        "subjects.missing.params.seed",
        "subjects.reference.provider",
        "workload.params.inference_batch_size.no_such_key",
    ],
)
def test_matrix_rejects_unknown_or_semantic_paths(tmp_path: Path, path: str) -> None:
    config = _suite_dict()
    config["scenarios"][0]["matrix"]["parameters"] = {path: [1, 2]}
    with pytest.raises(ConfigError, match="matrix parameter path"):
        load_suite(_write_suite(tmp_path, config))


def test_matrix_can_expand_subject_and_dataset_parameters(tmp_path: Path) -> None:
    config = _suite_dict()
    config["scenarios"][0]["matrix"] = {
        "parameters": {
            "dataset.params.seed": [1, 2],
            "subjects.candidate.params.seed": [3, 4],
        },
        "max_scenarios": 4,
    }
    suite = load_suite(_write_suite(tmp_path, config))
    assert len(suite.scenarios) == 4
    assert {
        (scenario.dataset.params["seed"], scenario.subjects["candidate"].params["seed"])
        for scenario in suite.scenarios
    } == {(1, 3), (1, 4), (2, 3), (2, 4)}


def test_matrix_size_rejected_before_expansion(tmp_path: Path) -> None:
    config = _suite_dict()
    config["scenarios"][0]["matrix"]["max_scenarios"] = 2
    with pytest.raises(ConfigError, match="expands to 3 cases"):
        load_suite(_write_suite(tmp_path, config))


def test_suite_total_size_limit_is_enforced(tmp_path: Path) -> None:
    config = _suite_dict()
    config["max_scenarios"] = 2
    with pytest.raises(ConfigError, match="max_scenarios=2"):
        load_suite(_write_suite(tmp_path, config))


def test_duplicate_expanded_scenario_names_are_rejected(tmp_path: Path) -> None:
    config = _suite_dict()
    config["scenarios"].append(deepcopy(config["scenarios"][0]))
    with pytest.raises(ConfigError, match="names must be unique"):
        load_suite(_write_suite(tmp_path, config))


def test_invalid_subjects_and_phases_are_rejected(tmp_path: Path) -> None:
    config = _suite_dict()
    del config["scenarios"][0]["subjects"]["reference"]
    with pytest.raises(ValidationError, match="comparisons require"):
        load_suite(_write_suite(tmp_path, config))

    config = _suite_dict()
    config["scenarios"][0]["workload"]["phases"]["predict"]["state"] = "mutable"
    with pytest.raises(ValidationError):
        load_suite(_write_suite(tmp_path, config))


def test_single_subject_without_comparator_is_valid(tmp_path: Path) -> None:
    config = _suite_dict()
    scenario = config["scenarios"][0]
    del scenario["subjects"]["reference"]
    del scenario["compare"]
    del scenario["matrix"]
    suite = load_suite(_write_suite(tmp_path, config))
    assert len(suite.scenarios) == 1
    assert suite.scenarios[0].compare is None


def test_unknown_fields_and_invalid_provider_paths_are_rejected(
    tmp_path: Path,
) -> None:
    config = _suite_dict()
    config["scenarios"][0]["workload"]["unknown"] = 1
    with pytest.raises(ValidationError, match="unknown"):
        load_suite(_write_suite(tmp_path, config))

    config = _suite_dict()
    config["scenarios"][0]["dataset"]["provider"] = "not_a_python_path"
    with pytest.raises(ValidationError, match="module:object"):
        load_suite(_write_suite(tmp_path, config))


def test_duplicate_yaml_keys_and_unsafe_tags_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.yaml"
    path.write_text(
        "schema: omniad-bench/v1\nsuite: a\nsuite: b\nscenarios: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Duplicate YAML"):
        load_suite(path)

    path.write_text(
        "!!python/object/apply:os.system ['echo not-executed']",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_suite(path)


def test_nonfinite_yaml_values_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(
        yaml.safe_dump(_suite_dict()).replace(
            "inference_batch_size: 1", "inference_batch_size: .nan"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="finite JSON-compatible"):
        load_suite(path)


def test_scenario_specification_rejects_non_boolean_measurement(tmp_path: Path) -> None:
    config = _suite_dict()
    config["scenarios"][0]["workload"]["phases"]["fit"]["measure"] = "false"
    with pytest.raises(ValidationError):
        load_suite(_write_suite(tmp_path, config))


def test_scenario_is_frozen_at_model_level() -> None:
    config = _suite_dict()
    raw = SuiteSpec.model_validate(config)
    suite = resolve_suite(raw)
    with pytest.raises(ValidationError):
        suite.scenarios[0].name = "changed"


def test_schema_version_is_explicit(tmp_path: Path) -> None:
    config = _suite_dict()
    assert config["schema"] == SCHEMA_VERSION
    suite = load_suite(_write_suite(tmp_path, config))
    assert suite.schema_version == SCHEMA_VERSION
    assert suite.model_dump(mode="json", by_alias=True)["schema"] == SCHEMA_VERSION

    config["schema"] = "omniad-bench/v2"
    with pytest.raises(ValidationError):
        load_suite(_write_suite(tmp_path, config))


def test_schema_python_field_does_not_shadow_pydantic_method() -> None:
    spec = SuiteSpec.model_validate(_suite_dict())
    assert spec.schema_version == SCHEMA_VERSION
    assert callable(SuiteSpec.schema)


def test_standard_profile_uses_declared_defaults() -> None:
    profiles = builtin_profiles()
    assert profiles["standard"].model_dump()["worker_groups"] == 3
    assert profiles["standard"].model_dump()["trials_per_worker"] == 5
    assert profiles["quick"].warmup_mutating == profiles["standard"].warmup_mutating


def test_profile_merge_is_validated_again() -> None:
    # Deliberately construct an invalid Python object to cover a bypassed
    # preliminary validation. The resolver must still reject its values.
    spec = SuiteSpec.model_validate(_suite_dict())
    bad = ProfileOverride.model_construct(extends="standard", worker_groups=-1)
    object.__setattr__(spec, "measurement_profiles", {"fast": bad})
    with pytest.raises(ValidationError, match="worker_groups"):
        resolve_suite(spec)


def test_plan_does_not_count_unmeasured_phases(tmp_path: Path) -> None:
    config = _suite_dict()
    config["scenarios"][0]["workload"]["phases"]["fit"]["measure"] = False
    config["measurement_profiles"]["fast"]["warmup_readonly"] = 0
    plan = plan_suite(load_suite(_write_suite(tmp_path, config)))
    assert plan.total_timed_trials == 3 * 2 * 2 * 4
    assert plan.total_warmup_calls == 0


def test_cli_validate_and_plan_save_resolved_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_file = _write_suite(tmp_path, _suite_dict())
    output_file = tmp_path / "resolved.json"

    assert main(["validate", str(input_file)]) == 0
    assert "Providers and devices have not been checked" in capsys.readouterr().out

    assert main(["plan", str(input_file), "--output", str(output_file)]) == 0
    text = capsys.readouterr().out
    assert "Total estimated timed trials" in text
    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert saved["schema"] == SCHEMA_VERSION
    assert "schema_version" not in saved
    assert len(saved["scenarios"]) == 3
    assert saved["scenarios"][0]["measurement"]["trials_per_worker"] == 4


def test_cli_device_override_preserves_resolved_scenario(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _suite_dict()
    config["scenarios"][0]["device"] = "cpu"
    path = _write_suite(tmp_path, config)
    original = load_suite(path)
    selected = original.scenarios[1]
    output = tmp_path / "resolved.json"

    arguments = [
        "plan",
        str(path),
        "--scenario",
        selected.name,
        "--device",
        "cuda:1",
        "--output",
        str(output),
    ]
    assert main(arguments) == 0
    assert "device=cuda:1" in capsys.readouterr().out
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert len(saved["scenarios"]) == 1
    assert saved["scenarios"][0] == {
        **selected.model_dump(mode="json"),
        "device": "cuda:1",
    }
    assert load_suite(path) == original


@pytest.mark.parametrize("device", ["auto", "", " "])
def test_cli_rejects_implicit_device_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], device: str
) -> None:
    path = _write_suite(tmp_path, _suite_dict())
    assert main(["validate", str(path), "--device", device]) == 2
    assert "Scenario device must be explicit" in capsys.readouterr().err


def test_cli_rejects_bad_suite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "bad.yaml"
    file.write_text("suite: missing-schema\n", encoding="utf-8")
    assert main(["validate", str(file)]) == 2
    assert "Invalid benchmark suite" in capsys.readouterr().err
