"""Turn saved execution records into descriptive benchmark reports.

Flow
----
cli.main() calls generate_report() after a persisted run or directly
through the offline report command. result_store.load_run() supplies the
resolved config.Suite and the saved ScenarioRecord objects.

The records contain engine.ScenarioExecution results: dataset provenance,
functional outcomes, comparison verdicts and the timing hierarchy created in
measurement (phase, worker group, trial round and subject observation).
This module does not rerun the models or call the original providers.

metrics.assess_timing() checks the saved timing series once per scenario.
All role summaries reuse its per-phase status and measurements. Timing
statistics use seconds per actual call, then medians within and across worker
groups. Paired differences and ratios use matching trial rounds only, and
additionally require functional equivalence, consistent dataset provenance
and an eligible state policy. Incomplete series remain diagnostic.

result_io.atomic_text() writes the derived summary CSV, paired CSV and
Markdown report. Raw results, resolved configuration and manifest are never
rewritten by reporting. Metric handlers are not re-executed.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import median, quantiles

from benchmarks.config import Scenario
from benchmarks.engine import ScenarioExecution
from benchmarks.measurement import PhaseMeasurement
from benchmarks.metrics import PhaseTiming, assess_timing, seconds_per_call
from benchmarks.result_io import atomic_text
from benchmarks.result_store import load_run


@dataclass(frozen=True)
class SummaryRow:
    scenario: str
    phase: str
    role: str
    status: str
    comparison: str
    observations: int
    workers: int
    median_seconds_per_call: float | None = None
    q1_seconds_per_call: float | None = None
    q3_seconds_per_call: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class PairedRow:
    scenario: str
    phase: str
    candidate: str
    workers: int
    pairs: int
    median_difference_seconds: float
    median_candidate_reference_ratio: float
    ratio_ci_low: float | None = None
    ratio_ci_high: float | None = None
    ratio_ci_coverage: float | None = None
    reference_first_ratio: float | None = None
    candidate_first_ratio: float | None = None


def _median_interval(
    values: list[float]
) -> tuple[float | None, float | None, float | None]:
    """Distribution-free median interval using independent worker medians.

    Use the narrowest symmetric order-statistic interval with at least 95%
    nominal coverage under independent, identically distributed workers.
    Return no interval when the sample is too small.
    """
    ordered = sorted(values)
    n = len(ordered)
    if n < 6:
        return None, None, None
    tail = 0.0
    best: tuple[float | None, float | None, float | None] = (None, None, None)
    for k in range(n // 2):
        tail += math.comb(n, k) / 2**n
        coverage = 1.0 - 2.0 * tail
        if coverage < 0.95:
            break
        best = (ordered[k], ordered[n - k - 1], coverage)
    return best


def _comparison(scenario: Scenario, result: ScenarioExecution, phase: str) -> str:
    if scenario.compare is None:
        return "not_requested"
    checks = [item for item in result.comparisons if item.phase == phase]
    if any(item.status == "fail" for item in checks):
        return "fail"
    expected = {
        (group, role)
        for group in range(scenario.measurement.worker_groups)
        for role in scenario.subjects
        if role != "reference"
    }
    if (
        len(checks) == len(expected)
        and {(item.worker_group, item.candidate) for item in checks} == expected
        and all(item.status == "pass" for item in checks)
    ):
        return "pass"
    return "inconclusive"


def _summary(
    scenario: Scenario,
    result: ScenarioExecution,
    phase: str,
    role: str,
    timing: PhaseTiming,
    comparison: str,
) -> SummaryRow:
    """Summarize one role using the already assessed phase status."""
    measurements = timing.measurements
    worker_values: dict[int, list[float]] = {}
    reasons: list[str] = []
    for measurement in measurements:
        if measurement.reason:
            reasons.append(measurement.reason)
        for round_ in measurement.rounds:
            for observation in round_.observations:
                if observation.role != role:
                    continue
                value = seconds_per_call(observation)
                if value is not None:
                    worker_values.setdefault(measurement.worker_group, []).append(value)
                else:
                    reasons.append(observation.reason or "Invalid or incomplete timing")
    values = [median(samples) for samples in worker_values.values()]
    count = sum(len(samples) for samples in worker_values.values())
    functional_errors = [
        item.error or "Functional trial failed"
        for item in result.phases
        if item.phase == phase and item.role == role and item.status != "ok"
    ]
    reasons.extend(functional_errors)
    if result.error:
        reasons.append(result.error)
    if timing.status == "inconclusive":
        if not measurements:
            reasons.append("No timing recorded; see functional checks")
        else:
            reasons.append("Incomplete or underresolved measurement series")
    if comparison not in ("pass", "not_requested"):
        reasons.append("Not publishable as an A/B comparison")
    quartiles = quantiles(values, n=4, method="inclusive") if len(values) >= 2 else []
    return SummaryRow(
        scenario=scenario.name,
        phase=phase,
        role=role,
        status=timing.status,
        comparison=comparison,
        observations=count,
        workers=len(values),
        median_seconds_per_call=median(values) if values else None,
        q1_seconds_per_call=quartiles[0] if quartiles else None,
        q3_seconds_per_call=quartiles[2] if quartiles else None,
        reason="; ".join(dict.fromkeys(reasons)),
    )


def _dataset_consistent(scenario: Scenario, result: ScenarioExecution) -> bool:
    """Independent groups must describe the same dataset snapshot and split."""
    datasets = result.datasets
    if (
        not datasets
        or len(datasets) != scenario.measurement.worker_groups
        or {item.worker_group for item in datasets}
        != set(range(scenario.measurement.worker_groups))
    ):
        return False
    first = datasets[0]
    return all(
        item.metadata == first.metadata
        and set(item.splits) == set(first.splits)
        and set(item.targets) == set(first.targets)
        for item in datasets
    )


def _paired(
    scenario: Scenario,
    phase: str,
    measurements: tuple[PhaseMeasurement, ...],
) -> list[PairedRow]:
    """Aggregate already validated and comparable matched rounds."""
    output: list[PairedRow] = []
    for candidate in scenario.subjects:
        if candidate == "reference":
            continue
        differences: list[float] = []
        ratios: list[float] = []
        reference_first: list[float] = []
        candidate_first: list[float] = []
        pairs = 0
        for measurement in measurements:
            group_differences: list[float] = []
            group_ratios: list[float] = []
            group_ref_first: list[float] = []
            group_cand_first: list[float] = []
            for round_ in measurement.rounds:
                by_role = {obs.role: obs for obs in round_.observations}
                reference = seconds_per_call(by_role["reference"])
                value = seconds_per_call(by_role[candidate])
                if reference is None or value is None or reference <= 0:
                    break
                ratio = value / reference
                if not math.isfinite(ratio):
                    break
                group_differences.append(value - reference)
                group_ratios.append(ratio)
                if by_role["reference"].order_index < by_role[candidate].order_index:
                    group_ref_first.append(ratio)
                else:
                    group_cand_first.append(ratio)
            if len(group_ratios) != len(measurement.rounds):
                break
            differences.append(median(group_differences))
            ratios.append(median(group_ratios))
            if group_ref_first:
                reference_first.append(median(group_ref_first))
            if group_cand_first:
                candidate_first.append(median(group_cand_first))
            pairs += len(group_ratios)
        if len(ratios) == len(measurements):
            low, high, coverage = _median_interval(ratios)
            output.append(
                PairedRow(
                    scenario=scenario.name,
                    phase=phase,
                    candidate=candidate,
                    workers=len(ratios),
                    pairs=pairs,
                    median_difference_seconds=median(differences),
                    median_candidate_reference_ratio=median(ratios),
                    ratio_ci_low=low,
                    ratio_ci_high=high,
                    ratio_ci_coverage=coverage,
                    reference_first_ratio=(
                        median(reference_first)
                        if len(reference_first) == len(ratios)
                        else None
                    ),
                    candidate_first_ratio=(
                        median(candidate_first)
                        if len(candidate_first) == len(ratios)
                        else None
                    ),
                )
            )
    return output


def _csv(rows: list[SummaryRow] | list[PairedRow], columns: list[str]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return stream.getvalue()


def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def format_console_summary(run_dir: Path) -> str:
    """Present generated reports without reassessing timing or pair eligibility."""
    reports = run_dir / "reports"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    with (reports / "summary.csv").open(encoding="utf-8", newline="") as source:
        summary = list(csv.DictReader(source))
    with (reports / "paired.csv").open(encoding="utf-8", newline="") as source:
        paired = list(csv.DictReader(source))

    def duration(value: str) -> str:
        return f"{float(value) * 1000:.4g}" if value else "—"

    lines = [f"Benchmark: {manifest['suite']} [{manifest['status']}]"]
    for scenario in manifest["scenarios"]:
        name = scenario["name"]
        lines.extend(["", f"{name} [{scenario['status']}]"])
        rows = [row for row in summary if row["scenario"] == name]
        if not rows:
            lines.append("  No finalized timing summary.")
            continue
        # A role is arbitrary, so do not assume exactly two subjects.
        table = [("Phase", "Role", "Median ms/call", "Timing", "Comparison")]
        table.extend(
            (
                row["phase"],
                row["role"],
                duration(row["median_seconds_per_call"]),
                row["status"],
                row["comparison"],
            )
            for row in rows
        )
        widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
        for index, cells in enumerate(table):
            lines.append(
                "  "
                + "  ".join(
                    value.rjust(width) if i == 2 else value.ljust(width)
                    for i, (value, width) in enumerate(zip(cells, widths))
                ).rstrip()
            )
            if index == 0:
                lines.append("  " + "  ".join("-" * width for width in widths))
        pairs = [row for row in paired if row["scenario"] == name]
        for pair in pairs:
            ratio = float(pair["median_candidate_reference_ratio"])
            interval = ""
            if pair["ratio_ci_low"] and pair["ratio_ci_high"]:
                low, high = float(pair["ratio_ci_low"]), float(pair["ratio_ci_high"])
                interval = f"; >=95% median interval [{low:.4g}, {high:.4g}]"
            lines.append(
                f"  {pair['phase']}: {pair['candidate']}/reference = "
                f"{ratio:.4g}x ({pair['pairs']} pairs, {pair['workers']} workers)"
                + interval
            )
        if not pairs:
            lines.append("  No eligible paired timing ratios.")
        if scenario["status"] != "completed" or any(
            row["status"] != "ok" or row["comparison"] not in ("pass", "not_requested")
            for row in rows
        ):
            lines.append("  See report.md for diagnostics; timing may be diagnostic.")
    lines.extend(
        [
            "",
            f"Report: {reports / 'report.md'}",
            f"Tables: {reports / 'summary.csv'}, {reports / 'paired.csv'}",
            f"Raw results: {run_dir / 'scenarios'}/",
        ]
    )
    return "\n".join(lines)


def generate_report(run_dir: Path) -> Path:
    """Regenerate CSV and Markdown without importing providers or modifying raw data."""
    manifest, suite, records = load_run(run_dir)
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    summary: list[SummaryRow] = []
    paired: list[PairedRow] = []
    details: list[str] = []
    for index, (scenario, record) in enumerate(zip(suite.scenarios, records)):
        details.extend(["", f"### {_cell(scenario.name)}"])
        if record is None:
            details.append(
                "Pending/interrupted: no finalized scenario record. "
                f"Worker progress, if present: `checkpoints/{index:04d}/`."
            )
            continue
        result = record.execution
        if scenario.device is not None:
            details.append(f"Requested device: {_cell(scenario.device)}.")
        details.append(
            f"Status: {result.status}. Raw: [JSON](../scenarios/{index:04d}.json)."
        )
        if result.error:
            details.append(f"Error: {_cell(result.error)}")
        for metric in record.metrics:
            details.append(
                f"- Metric {_cell(metric.name)}: {metric.status}"
                + (f" — {_cell(metric.reason)}" if metric.reason else "")
            )
        for phase_result in result.phases:
            if phase_result.metadata:
                metadata = json.dumps(
                    phase_result.metadata,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                details.append(
                    f"- Functional metadata, group {phase_result.worker_group}, "
                    f"{_cell(phase_result.phase)}/{_cell(phase_result.role)}: "
                    f"{_cell(metadata)}"
                )
        for verdict in result.comparisons:
            details.append(
                f"- Group {verdict.worker_group}, {_cell(verdict.phase)}, "
                f"{_cell(verdict.candidate)}: {verdict.status}"
                + (f" — {_cell(verdict.reason)}" if verdict.reason else "")
            )
        for warning in result.warnings:
            details.append(f"- Warning: {_cell(warning)}")
        # Reading the saved raw record is a new trust boundary. Assess each
        # phase once, then share the verdict with every report consumer.
        assessment = assess_timing(scenario, result)
        dataset_consistent = scenario.compare is not None and _dataset_consistent(
            scenario, result
        )
        if scenario.compare is not None and not dataset_consistent:
            details.append(
                "- A/B ratios omitted: dataset provenance is missing or inconsistent "
                "across the planned worker groups."
            )
        recorded_timing = next(
            (
                metric.status
                for metric in record.metrics
                if metric.name == "elapsed_time"
            ),
            None,
        )
        # A timing-only partial result can retain independently complete phases.
        # A failed functional comparison invalidates the scenario, including
        # timings collected solely for diagnostics.
        comparisons = {
            phase: _comparison(scenario, result, phase)
            for phase in scenario.workload.phases
        }
        functional_pass = all(
            status in ("pass", "not_requested") for status in comparisons.values()
        )
        timing_available = (
            recorded_timing == assessment.status
            and assessment.status in ("ok", "inconclusive")
            and result.status != "failed"
            and functional_pass
        )
        if recorded_timing == "ok" and assessment.status != "ok":
            details.append(
                "- Warning: stored elapsed_time status is ok, but the saved "
                f"observations assess as {assessment.status}. A/B ratios omitted."
            )
        if not functional_pass:
            details.append(
                "- A/B ratios omitted: functional comparison did not pass "
                "for every phase of the scenario."
            )
        if timing_available and result.status == "partial":
            details.append(
                "- Partial scenario: only complete, passing phases are eligible "
                "for paired ratios; the scenario remains partial."
            )
        for phase, phase_spec in scenario.workload.phases.items():
            timing = assessment.phases[phase]
            comparison = comparisons[phase]
            summary.extend(
                _summary(scenario, result, phase, role, timing, comparison)
                for role in scenario.subjects
            )
            if scenario.compare is not None and phase_spec.state == "cumulative":
                details.append(
                    f"- {_cell(phase)}: A/B ratios omitted for cumulative state; "
                    "a fresh functional check does not validate the entire history."
                )
            if (
                timing_available
                and timing.status == "ok"
                and comparison == "pass"
                and dataset_consistent
                and phase_spec.state != "cumulative"
                and all(m.comparable for m in timing.measurements)
            ):
                paired.extend(_paired(scenario, phase, timing.measurements))
    lines = [
        f"# Benchmark run: {_cell(manifest.suite)}",
        "",
        f"Run ID: {manifest.run_id}; status: {manifest.status}.",
        f"Schema: {manifest.schema_version}; "
        f"methodology: {manifest.methodology_version}.",
        "",
        "## Timing",
        "",
        "Each timed portion includes execute + user-facing output. "
        "Setup and cleanup are excluded. Durations are normalized by calls.",
        "Medians and quartiles are calculated over worker-level medians; "
        "they describe observed variability, not confidence intervals.",
        "Incomplete or failed phase series are diagnostic only. A/B ratios require "
        "complete paired trials, matching dataset provenance and passing functional "
        "checks. Cumulative phases require additional history validation.",
        "",
        "| Scenario | Phase | Role | Status | Comparison | Observations | Workers "
        "| Median s/call | Q1 | Q3 | Notes |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append("| " + " | ".join(_cell(v) for v in asdict(row).values()) + " |")
    lines.extend(
        [
            "",
            "## Paired timing",
            "",
            "Candidate minus reference and candidate/reference, computed per matched "
            "round, then summarized within and across workers. These are not proof "
            "of wrapper overhead. The ratio interval uses independent worker-level "
            "medians and a symmetric distribution-free order-statistic interval "
            "with at least 95% nominal coverage (assuming i.i.d. workers). "
            "It is omitted with fewer than six workers. Order-specific ratios "
            "are diagnostics, not separate independent samples.",
            "",
            "| Scenario | Phase | Candidate | Workers | Pairs "
            "| Difference s/call | Ratio | CI low | CI high | Nominal coverage "
            "| Reference first | Candidate first |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pair in paired:
        lines.append("| " + " | ".join(_cell(v) for v in asdict(pair).values()) + " |")
    if not paired:
        lines.extend(["", "No eligible paired series."])
    lines.extend(["", "## Scenario diagnostics", *details, "", "## Environment", ""])
    for key in (
        "python",
        "platform",
        "cpu",
        "logical_cpu_count",
        "omniad_version",
        "git_commit",
        "git_dirty",
        "nvidia_devices",
    ):
        lines.append(f"- {key}: {_cell(environment.get(key))}")
    for warning in environment.get("warnings", []):
        lines.append(f"- {_cell(warning)}")
    lines.extend(
        [
            "",
            "[Resolved configuration](../resolved_config.yaml) · "
            "[Environment and package versions](../environment.json) · "
            "[Manifest](../manifest.json)",
            "",
        ]
    )
    reports = run_dir / "reports"
    reports.mkdir(exist_ok=True)
    atomic_text(
        reports / "summary.csv", _csv(summary, [f.name for f in fields(SummaryRow)])
    )
    atomic_text(
        reports / "paired.csv", _csv(paired, [f.name for f in fields(PairedRow)])
    )
    report = reports / "report.md"
    atomic_text(report, "\n".join(lines))
    return report
