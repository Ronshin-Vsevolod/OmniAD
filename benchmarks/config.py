"""Static configuration of domain-independent benchmark experiments.

Flow
----
YAML -> SuiteSpec -> resolve_suite() -> Suite -> planning.plan_suite().

ProviderSpec and ScenarioSpec describe user input.
MeasurementProfile and ProfileOverride describe measurement budgets and
their inheritance.
Scenario and Suite contain matrix-expanded, resolved configurations.

This module checks configuration structure and references, not whether
provider implementations, datasets or devices actually work. No benchmark
workloads are executed here.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any, Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SchemaVersion = Literal["omniad-bench/v1"]
SCHEMA_VERSION: Final[SchemaVersion] = "omniad-bench/v1"

# Format: <module>[.<submodule>...]:<object>[.<attribute>...]
_PROVIDER_PATH = re.compile(
    r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$"
)


class ConfigError(ValueError):
    """Invalid benchmark YAML or semantic configuration."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ProviderSpec(_StrictModel):
    """Trusted Python provider referenced by module:object."""

    provider: str
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provider")
    @classmethod
    def valid_provider(cls, value: str) -> str:
        if not _PROVIDER_PATH.fullmatch(value):
            raise ValueError("expected a Python provider path 'module:object'")
        return value


StatePolicy = Literal[
    "fresh_trial", "reuse_fitted_readonly", "restore_snapshot", "cumulative"
]


class PhaseSpec(_StrictModel):
    """Declared phase and required initial-state policy."""

    state: StatePolicy
    measure: bool = True


class WorkloadSpec(ProviderSpec):
    """Workload provider and explicitly requested phases."""

    phases: dict[str, PhaseSpec] = Field(min_length=1)

    @field_validator("phases")
    @classmethod
    def valid_phase_names(cls, value: dict[str, PhaseSpec]) -> dict[str, PhaseSpec]:
        if any(not name.strip() for name in value):
            raise ValueError("phase names must be non-empty")
        return value


class ComparisonSpec(ProviderSpec):
    """Policy for comparing independently obtained user-facing results."""

    on_failure: Literal[
        "invalidate_comparison", "allow_failed_comparison_for_diagnostics"
    ] = "invalidate_comparison"


class MetricSpec(_StrictModel):
    """Metric request; 'when' is a declarative applicability hint."""

    name: str = Field(min_length=1)
    when: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ResultsSpec(_StrictModel):
    """Minimum required raw-result retention policy."""

    retain_raw: Literal[True] = True


class MatrixSpec(_StrictModel):
    """Finite Cartesian product over existing scenario parameter paths."""

    parameters: dict[str, list[Any]] = Field(min_length=1)
    max_scenarios: int = Field(default=12, ge=1)

    @field_validator("parameters")
    @classmethod
    def valid_axes(cls, value: dict[str, list[Any]]) -> dict[str, list[Any]]:
        if any(not axis or not options for axis, options in value.items()):
            raise ValueError("matrix axes must have a name and non-empty options")
        return value


class MeasurementProfile(_StrictModel):
    """Resolved execution budget; no workload semantics belong here."""

    worker_groups: int = Field(default=3, ge=1)
    trials_per_worker: int = Field(default=5, ge=1)
    warmup_readonly: int = Field(default=2, ge=0)
    warmup_mutating: int = Field(default=0, ge=0)
    min_batch_seconds: float = Field(default=0.20, gt=0)
    max_case_duration_seconds: float = Field(default=900.0, gt=0)
    ordering: Literal["balanced_random"] = "balanced_random"
    ordering_seed: int = 0
    isolation: Literal["subprocess"] = "subprocess"
    cleanup: Literal["before_scenario", "between_trials", "never"] = "before_scenario"
    gpu_sync: Literal["auto", "required", "none"] = "auto"
    timing: bool = True
    memory: Literal["off", "separate_run"] = "off"


class ProfileOverride(_StrictModel):
    """Optional overrides extending one named measurement profile."""

    extends: str = "standard"
    worker_groups: int | None = Field(default=None, ge=1)
    trials_per_worker: int | None = Field(default=None, ge=1)
    warmup_readonly: int | None = Field(default=None, ge=0)
    warmup_mutating: int | None = Field(default=None, ge=0)
    min_batch_seconds: float | None = Field(default=None, gt=0)
    max_case_duration_seconds: float | None = Field(default=None, gt=0)
    ordering: Literal["balanced_random"] | None = None
    ordering_seed: int | None = None
    isolation: Literal["subprocess"] | None = None
    cleanup: Literal["before_scenario", "between_trials", "never"] | None = None
    gpu_sync: Literal["auto", "required", "none"] | None = None
    timing: bool | None = None
    memory: Literal["off", "separate_run"] | None = None

    @model_validator(mode="after")
    def no_null_overrides(self) -> ProfileOverride:
        for name in self.model_fields_set:
            if getattr(self, name) is None:
                raise ValueError(
                    f"profile override {name!r} cannot be null; omit it instead"
                )
        return self


class ScenarioSpec(_StrictModel):
    """Scenario as declared in YAML, before matrix expansion."""

    name: str = Field(min_length=1)
    description: str = ""
    device: str | None = None
    dataset: ProviderSpec
    subjects: dict[str, ProviderSpec] = Field(min_length=1)
    workload: WorkloadSpec
    compare: ComparisonSpec | None = None
    metrics: list[str | MetricSpec] = Field(default_factory=list)
    matrix: MatrixSpec | None = None
    measurement: str = "standard"
    results: ResultsSpec = Field(default_factory=ResultsSpec)

    @model_validator(mode="after")
    def check_subjects(self) -> ScenarioSpec:
        if any(not name.strip() for name in self.subjects):
            raise ValueError("subject roles must be non-empty")
        if self.compare is not None and (
            len(self.subjects) < 2 or "reference" not in self.subjects
        ):
            raise ValueError(
                "comparisons require 'reference' and at least one other subject"
            )
        if not self.measurement.strip():
            raise ValueError("measurement profile name must be non-empty")
        names = [
            metric if isinstance(metric, str) else metric.name
            for metric in self.metrics
        ]
        if any(not name.strip() for name in names):
            raise ValueError("metric names must be non-empty")
        if len(names) != len(set(names)):
            raise ValueError("Duplicate metric request")
        return self


class SuiteSpec(_StrictModel):
    """Top-level YAML specification, before profile and matrix resolution."""

    schema_version: SchemaVersion = Field(alias="schema")
    suite: str = Field(min_length=1)
    measurement_profiles: dict[str, ProfileOverride] = Field(default_factory=dict)
    scenarios: list[ScenarioSpec] = Field(min_length=1)
    max_scenarios: int = Field(default=100, ge=1)

    @field_validator("measurement_profiles")
    @classmethod
    def check_profile_names(
        cls, value: dict[str, ProfileOverride]
    ) -> dict[str, ProfileOverride]:
        if any(not name.strip() for name in value):
            raise ValueError("profile names must be non-empty")
        return value


class Scenario(_StrictModel):
    """Expanded, fully resolved scenario for one mathematical task."""

    name: str
    source_name: str
    description: str
    device: str | None = None
    dataset: ProviderSpec
    subjects: dict[str, ProviderSpec]
    workload: WorkloadSpec
    compare: ComparisonSpec | None
    metrics: list[str | MetricSpec]
    measurement_name: str
    measurement: MeasurementProfile
    results: ResultsSpec

    @model_validator(mode="after")
    def check_device(self) -> Scenario:
        """An explicit device belongs to the task, not its measurement budget."""
        if self.device is not None and (
            not self.device.strip() or self.device == "auto"
        ):
            raise ValueError("Scenario device must be explicit")
        for spec in (*self.subjects.values(), self.workload):
            if "device" in spec.params:
                raise ValueError("Declare device only at scenario level")
        return self

    def execution_params(self, spec: ProviderSpec) -> dict[str, Any]:
        """Pass the same declared device to subject and workload providers."""
        params = dict(spec.params)
        if self.device is not None:
            params["device"] = self.device
        return params


class Suite(_StrictModel):
    """Validated experiment suite, independent of any model execution."""

    schema_version: SchemaVersion = Field(default=SCHEMA_VERSION, alias="schema")
    name: str
    scenarios: tuple[Scenario, ...]


def builtin_profiles() -> dict[str, MeasurementProfile]:
    """Return budgets; ``standard`` uses the defaults in MeasurementProfile.

    For all resolved values in one place, inspect
    ``builtin_profiles()["standard"].model_dump()``.
    """
    return {
        "quick": MeasurementProfile(
            worker_groups=2,
            trials_per_worker=3,
            warmup_readonly=1,
            min_batch_seconds=0.05,
            max_case_duration_seconds=120.0,
        ),
        "standard": MeasurementProfile(),
        "acceptance": MeasurementProfile(
            worker_groups=10,
            trials_per_worker=10,
            warmup_mutating=1,
            min_batch_seconds=0.001,
            max_case_duration_seconds=7200.0,
            ordering_seed=42,
        ),
        "publication": MeasurementProfile(
            worker_groups=5,
            trials_per_worker=10,
            warmup_readonly=3,
            min_batch_seconds=0.50,
            max_case_duration_seconds=7200.0,
        ),
    }


def _resolve_profiles(
    custom: dict[str, ProfileOverride],
) -> dict[str, MeasurementProfile]:
    """Resolve profile inheritance, rejecting missing parents and cycles.

    Built-in profiles cannot be overridden. User profiles inherit a parent
    budget and replace only explicitly supplied fields.
    """
    profiles = builtin_profiles()
    overlap = profiles.keys() & custom.keys()
    if overlap:
        raise ConfigError(f"Cannot override built-in profiles: {sorted(overlap)!r}")

    visiting: list[str] = []

    def resolve(name: str) -> MeasurementProfile:
        if name in profiles:
            return profiles[name]
        if name in visiting:
            raise ConfigError(
                "Cyclic measurement profile inheritance: "
                + " -> ".join([*visiting, name])
            )
        if name not in custom:
            raise ConfigError(f"Unknown measurement profile: {name!r}")

        visiting.append(name)
        parent = resolve(custom[name].extends)
        overrides = custom[name].model_dump(exclude={"extends"}, exclude_none=True)
        # Revalidate the merged profile; model_copy(update=...) skips validation.
        resolved = MeasurementProfile.model_validate(
            {**parent.model_dump(), **overrides}
        )
        visiting.pop()
        profiles[name] = resolved
        return resolved

    for profile_name in custom:
        resolve(profile_name)
    return profiles


def _matrix_path(document: dict[str, Any], path: str) -> list[str]:
    """Accept only existing dataset, subject or workload parameter paths."""
    parts = path.split(".")
    allowed = len(parts) >= 3 and (
        parts[:2] == ["dataset", "params"]
        or parts[:2] == ["workload", "params"]
        or (len(parts) >= 4 and parts[0] == "subjects" and parts[2] == "params")
    )
    if not allowed or any(not part for part in parts):
        raise ConfigError(f"Invalid matrix parameter path: {path!r}")
    node: Any = document
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"Unknown matrix parameter path: {path!r}")
        node = node[part]
    return parts


def _expand_scenario(
    spec: ScenarioSpec,
    profile: MeasurementProfile,
    remaining_cases: int,
    suite_limit: int,
) -> list[Scenario]:
    """Expand parameter combinations into independent resolved scenarios.

    Validate axis paths and size limits before creating the Cartesian product.
    Each result embeds its resolved measurement profile and source name.
    """
    base = spec.model_dump(exclude={"matrix"})
    axes = spec.matrix.parameters if spec.matrix else {}
    keys = list(axes)
    try:
        paths = [_matrix_path(base, key) for key in keys]
    except ConfigError as exc:
        raise ConfigError(f"Scenario {spec.name!r}: {exc}") from exc
    for left_index, left in enumerate(paths):
        for right in paths[left_index + 1 :]:
            if left == right[: len(left)] or right == left[: len(right)]:
                raise ConfigError("Overlapping matrix parameter paths are not allowed")

    combinations = 1
    for options in axes.values():
        combinations *= len(options)
    if spec.matrix and combinations > spec.matrix.max_scenarios:
        raise ConfigError(
            f"Scenario {spec.name!r} expands to {combinations} cases, "
            f"exceeding matrix.max_scenarios={spec.matrix.max_scenarios}"
        )
    if combinations > remaining_cases:
        raise ConfigError(
            f"Suite expands beyond max_scenarios={suite_limit}: "
            f"{combinations} additional cases, but only {remaining_cases} slots remain"
        )

    expanded: list[Scenario] = []
    for values in product(*(axes[key] for key in keys)):
        # The structured input is validated before expansion. A fresh JSON
        # round-trip avoids sharing mutable nested parameter values.
        concrete = json.loads(json.dumps(base, allow_nan=False))
        for parts, value in zip(paths, values):
            node = concrete
            for part in parts[:-1]:
                node = node[part]
            node[parts[-1]] = value

        label = ",".join(
            f"{key}={json.dumps(value, sort_keys=True, ensure_ascii=False)}"
            for key, value in zip(keys, values)
        )
        name = spec.name if not label else f"{spec.name}[{label}]"
        concrete["name"] = name
        concrete["source_name"] = spec.name
        concrete["measurement_name"] = spec.measurement
        concrete["measurement"] = profile.model_dump()
        expanded.append(Scenario.model_validate(concrete))
    return expanded


def resolve_suite(spec: SuiteSpec, *, profile: str | None = None) -> Suite:
    """Expand a typed suite, optionally selecting a built-in measurement budget."""
    profiles = _resolve_profiles(spec.measurement_profiles)
    if profile is not None and profile not in builtin_profiles():
        raise ConfigError(f"Unknown built-in measurement profile: {profile!r}")
    scenarios: list[Scenario] = []
    for scenario in spec.scenarios:
        if scenario.measurement not in profiles:
            raise ConfigError(
                f"Scenario {scenario.name!r} uses unknown measurement "
                f"profile {scenario.measurement!r}"
            )
        if profile is not None:
            scenario = scenario.model_copy(update={"measurement": profile})
        cases = _expand_scenario(
            scenario,
            profiles[scenario.measurement],
            spec.max_scenarios - len(scenarios),
            spec.max_scenarios,
        )
        scenarios.extend(cases)

    names = [scenario.name for scenario in scenarios]
    if len(names) != len(set(names)):
        raise ConfigError("Expanded scenario names must be unique")
    return Suite(
        schema=spec.schema_version, name=spec.suite, scenarios=tuple(scenarios)
    )


class _UniqueSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that also rejects duplicate mapping keys."""


def _unique_mapping(
    loader: _UniqueSafeLoader, node: yaml.nodes.MappingNode
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    # PyYAML's construct_object may be untyped in the installed stubs.
    construct_object = cast(
        Callable[[yaml.nodes.Node, bool], Any], loader.construct_object
    )
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = construct_object(key_node, True)
        if not isinstance(key, str):
            raise ConfigError("YAML mapping keys must be strings")
        if key in result:
            raise ConfigError(f"Duplicate YAML mapping key: {key!r}")
        result[key] = construct_object(value_node, True)
    return result


_UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def _read_suite_spec(path: str | Path) -> SuiteSpec:
    """Parse and validate one YAML document, without importing providers."""
    try:
        document = yaml.load(
            Path(path).read_text(encoding="utf-8"), Loader=_UniqueSafeLoader
        )
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError("Suite YAML must be a mapping")
    try:
        json.dumps(document, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ConfigError("Suite must contain finite JSON-compatible values") from exc
    return SuiteSpec.model_validate(document)


def load_suite(
    *paths: str | Path,
    profile: str | None = None,
    device: str | None = None,
) -> Suite:
    """Resolve one or more YAML files into a single executable suite.

    Each document keeps its own profile namespace. An explicit built-in
    profile overrides the measurement selection during scenario expansion.
    An explicit device overrides only the scenario-level requested device
    after expansion and validation, preserving scenario names and task
    parameters. Availability and support are determined by the providers
    when executed; no providers are imported or executed here.
    """
    if not paths:
        raise ConfigError("At least one suite is required")
    suites = [resolve_suite(_read_suite_spec(path), profile=profile) for path in paths]
    if len(suites) == 1:
        suite = suites[0]
    else:
        scenarios = tuple(case for item in suites for case in item.scenarios)
        if len({case.name for case in scenarios}) != len(scenarios):
            raise ConfigError("Combined scenario names must be unique")
        suite = Suite(name="+".join(item.name for item in suites), scenarios=scenarios)

    if device is None:
        return suite
    # Revalidate rather than overriding a frozen model without validation.
    scenarios = tuple(
        Scenario.model_validate({**case.model_dump(), "device": device})
        for case in suite.scenarios
    )
    return suite.model_copy(update={"scenarios": scenarios})
