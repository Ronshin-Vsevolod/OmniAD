"""Coordinate persistent benchmark runs around the existing execution engine.

Flow
----
cli.main() loads a resolved config.Suite and calls execute_run().
RunStore creates the run directory, resolved configuration and manifest.
For each scenario:

1. RunStore provides a checkpoint directory to engine.run_scenario().
2. The engine runs isolated workers and returns a ScenarioExecution with
   functional outcomes, comparison verdicts and raw observations produced by
   measurement.measure_phase(). Workers write checkpoints through result_io.
3. metrics.metric_availability() assesses the collected execution against
   the resolved scenario and its metric requests.
4. ScenarioRecord combines the execution and metric statuses.
   RunStore.save() persists the record and updates the manifest.

The original engine.run_scenario() and engine.run_suite() APIs remain usable
without persistent storage. This module does not implement scheduling,
model execution or metric-specific checks.

Reading
-------
load_run() restores the manifest, resolved suite and finalized records
for reporting.generate_report() without invoking providers. Pending runs
may retain worker checkpoints but have no finalized record for that scenario.
Derived reports are separate from the raw records and can be regenerated
without changing them.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict

from benchmarks.config import Suite
from benchmarks.engine import ScenarioExecution, run_scenario
from benchmarks.metrics import (
    MetricAvailability,
    MetricHandler,
    build_metric_registry,
    metric_availability,
    requested_metrics,
)
from benchmarks.result_io import atomic_json, atomic_text

SCHEMA_VERSION: Literal[1] = 1
METHODOLOGY_VERSION = "1.0"
RunStatus = Literal["pending", "completed", "partial", "failed"]


class RunEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: RunStatus = "pending"


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    methodology_version: str = METHODOLOGY_VERSION
    run_id: str
    suite: str
    started_at: str
    finished_at: str | None = None
    status: RunStatus = "pending"
    scenarios: list[RunEntry]


class ScenarioRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    methodology_version: str = METHODOLOGY_VERSION
    resolved_config: Literal["../resolved_config.yaml"] = "../resolved_config.yaml"
    execution: ScenarioExecution
    metrics: tuple[MetricAvailability, ...]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _command(args: list[str]) -> str | None:
    try:
        return (
            subprocess.check_output(
                args,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        return None


def capture_environment() -> dict[str, Any]:
    """Capture controller environment; do not import model backends or datasets."""
    versions = {
        name: dist.version
        for dist in metadata.distributions()
        if (name := dist.metadata.get("Name"))
    }
    cpu = platform.processor() or None
    if not cpu and platform.system() == "Linux":
        try:
            cpu = next(
                (
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name") and ":" in line
                ),
                None,
            )
        except OSError:
            pass
    return {
        "captured_at": _now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "BLIS_NUM_THREADS",
                "TOKENIZERS_PARALLELISM",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "packages": dict(sorted(versions.items())),
        "omniad_version": next(
            (version for name, version in versions.items() if name.lower() == "omniad"),
            None,
        ),
        "git_commit": _command(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[1]),
                "rev-parse",
                "HEAD",
            ]
        ),
        "git_dirty": (None if (dirty := _git_status()) is None else bool(dirty)),
        "nvidia_devices": _command(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "warnings": [
            "Missing hardware or version information is unknown, not absent.",
            "Thread settings and hardware describe the controller; providers "
            "may choose their own devices and thread counts.",
            "Actual device is not inferred from hardware inventory; see resolved "
            "configuration and optional provider-reported functional metadata.",
            "git_dirty covers tracked changes only.",
            "Checkpoints use atomic replacement without fsync; final records use "
            "fsync before replacement. Checkpoint I/O is outside measured intervals "
            "but may influence later observations.",
        ],
    }


def _git_status() -> str | None:
    try:
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[1]),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def scenario_path(run_dir: Path, index: int) -> Path:
    """Use generated filenames, never user-controlled scenario names as paths."""
    return run_dir / "scenarios" / f"{index:04d}.json"


class RunStore:
    """One new run, with immutable finalized scenario records and mutable manifest."""

    def __init__(self, output: Path, suite: Suite) -> None:
        output.mkdir(parents=True, exist_ok=True)
        started_at = _now()
        run_id = uuid4().hex
        self.directory = output / run_id
        self.directory.mkdir()
        (self.directory / "scenarios").mkdir()
        (self.directory / "checkpoints").mkdir()
        self.manifest = Manifest(
            run_id=run_id,
            suite=suite.name,
            started_at=started_at,
            scenarios=[RunEntry(name=s.name) for s in suite.scenarios],
        )
        atomic_text(
            self.directory / "resolved_config.yaml",
            yaml.safe_dump(
                suite.model_dump(mode="json", by_alias=True),
                sort_keys=False,
                allow_unicode=True,
            ),
        )
        atomic_json(self.directory / "environment.json", capture_environment())
        self._save_manifest()

    def _save_manifest(self) -> None:
        atomic_json(
            self.directory / "manifest.json", self.manifest.model_dump(mode="json")
        )

    def checkpoint_directory(self, index: int) -> Path:
        directory = self.directory / "checkpoints" / f"{index:04d}"
        directory.mkdir()
        return directory

    def save(self, index: int, record: ScenarioRecord) -> None:
        """Persist an already assembled record without evaluating its metrics."""
        entry = self.manifest.scenarios[index]
        path = scenario_path(self.directory, index)
        if entry.status != "pending" or path.exists():
            raise ValueError("Finalized scenario records must not be overwritten")
        if entry.name != record.execution.name:
            raise ValueError("Scenario record does not match manifest")
        if record.methodology_version != self.manifest.methodology_version:
            raise ValueError("Scenario methodology does not match manifest")
        atomic_json(path, record.model_dump(mode="json"))
        entry.status = record.execution.status
        self._save_manifest()

    def finish(self) -> None:
        statuses = {entry.status for entry in self.manifest.scenarios}
        if statuses == {"completed"}:
            self.manifest.status = "completed"
        elif statuses == {"failed"}:
            self.manifest.status = "failed"
        else:
            self.manifest.status = "partial"
        self.manifest.finished_at = _now()
        self._save_manifest()


def execute_run(
    suite: Suite,
    output: Path,
    *,
    metric_handlers: Mapping[str, MetricHandler] | None = None,
    on_scenario_done: Callable[[int, int, ScenarioRecord], None] | None = None,
) -> tuple[Path, tuple[ScenarioExecution, ...]]:
    """Persist each scenario, then optionally notify the caller of its result."""
    registry = build_metric_registry(metric_handlers)
    # Reject ambiguous requests before starting expensive model execution.
    for scenario in suite.scenarios:
        requested_metrics(scenario)
    store = RunStore(output, suite)
    results: list[ScenarioExecution] = []
    for index, scenario in enumerate(suite.scenarios):
        result = run_scenario(
            scenario, checkpoint_dir=store.checkpoint_directory(index)
        )
        record = ScenarioRecord(
            execution=result,
            metrics=metric_availability(scenario, result, registry=registry),
        )
        store.save(index, record)
        results.append(result)
        if on_scenario_done is not None:
            on_scenario_done(index + 1, len(suite.scenarios), record)
    store.finish()
    return store.directory, tuple(results)


def load_run(
    run_dir: Path,
) -> tuple[Manifest, Suite, tuple[ScenarioRecord | None, ...]]:
    """Read finalized records without resolving or importing model providers."""
    manifest = Manifest.model_validate_json(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.methodology_version != METHODOLOGY_VERSION:
        raise ValueError("Unsupported result methodology version")
    try:
        document = yaml.safe_load(
            (run_dir / "resolved_config.yaml").read_text(encoding="utf-8")
        )
    except yaml.YAMLError as exc:
        raise ValueError("Invalid saved resolved configuration") from exc
    suite = Suite.model_validate_json(json.dumps(document, allow_nan=False))
    if suite.name != manifest.suite or [s.name for s in suite.scenarios] != [
        entry.name for entry in manifest.scenarios
    ]:
        raise ValueError("Manifest and resolved configuration disagree")
    records: list[ScenarioRecord | None] = []
    for index, entry in enumerate(manifest.scenarios):
        path = scenario_path(run_dir, index)
        if not path.exists() and entry.status == "pending":
            records.append(None)
            continue
        record = ScenarioRecord.model_validate_json(path.read_text(encoding="utf-8"))
        if (
            record.methodology_version != manifest.methodology_version
            or record.execution.name != entry.name
            or (entry.status != "pending" and record.execution.status != entry.status)
        ):
            raise ValueError(f"Scenario record {index} does not match manifest")
        records.append(record)
    return manifest, suite, tuple(records)
