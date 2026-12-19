"""Validate, plan, execute and report benchmark suites."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from benchmarks.config import ConfigError, builtin_profiles, load_suite
from benchmarks.planning import format_plan, plan_suite
from benchmarks.reporting import format_console_summary, generate_report
from benchmarks.result_store import ScenarioRecord, execute_run


@contextmanager
def _thread_environment(threads: int | None) -> Iterator[None]:
    """Apply explicit thread limits to child workers, not later CLI invocations."""
    settings = (
        {}
        if threads is None
        else {
            key: str(threads)
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "BLIS_NUM_THREADS",
            )
        }
    )
    if threads == 1:
        settings["TOKENIZERS_PARALLELISM"] = "false"
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _print_progress(index: int, total: int, record: ScenarioRecord) -> None:
    """Display the persisted outcome without recalculating comparisons."""
    result = record.execution
    passed = sum(check.status == "pass" for check in result.comparisons)
    checks = f"{passed}/{len(result.comparisons)} passed"
    if not result.comparisons:
        checks = "no comparison results"
    timing = ", ".join(f"{metric.name}={metric.status}" for metric in record.metrics)
    print(
        f"[{index}/{total}] {result.name}: {result.status}; " f"{checks}; {timing}",
        file=sys.stderr,
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Validate, plan, or execute an expanded benchmark suite."""
    parser = argparse.ArgumentParser(
        prog="omniad-bench",
        description="Validate, preview or measure benchmark suites.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate suite YAML")

    plan = commands.add_parser("plan", help="Expand and preview a suite")
    plan.add_argument(
        "--output",
        type=Path,
        help="Write the fully resolved suite to JSON",
    )

    run = commands.add_parser("run", help="Verify and time configured phases")
    for command in (validate, plan, run):
        command.add_argument("config", type=Path, nargs="+")
        command.add_argument(
            "--profile",
            choices=tuple(builtin_profiles()),
            help="Override the measurement budget with a built-in profile",
        )
        command.add_argument(
            "--scenario",
            action="append",
            help="Select exact resolved scenario name; repeat to select several",
        )
        command.add_argument(
            "--device",
            help="Override requested device (e.g. cpu or cuda:0); no CPU fallback",
        )
    run.add_argument("--threads", type=int, help="Set numerical library thread limits")
    run.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Parent directory for a new uniquely identified run",
    )
    run.add_argument(
        "--json", action="store_true", help="Print the full machine-readable result"
    )
    report = commands.add_parser("report", help="Regenerate reports from saved results")
    report.add_argument("run_dir", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            print(generate_report(args.run_dir))
            return 0
        try:
            suite = load_suite(
                *args.config,
                profile=args.profile,
                device=args.device,
            )
            if args.scenario:
                names = set(args.scenario)
                selected = [s for s in suite.scenarios if s.name in names]
                if {s.name for s in selected} != names:
                    raise ConfigError("Unknown resolved scenario selection")
                suite = suite.model_copy(update={"scenarios": tuple(selected)})
        except (ValueError, OSError) as exc:
            print(f"Invalid benchmark suite: {exc}", file=sys.stderr)
            return 2
        if args.command == "validate":
            print(
                f"Valid: {suite.name} ({len(suite.scenarios)} expanded scenarios). "
                "Providers and devices have not been checked."
            )
        elif args.command == "plan":
            print(format_plan(plan_suite(suite)))
            if args.output is not None:
                args.output.write_text(
                    json.dumps(
                        suite.model_dump(mode="json", by_alias=True),
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        else:
            if args.threads is not None and args.threads < 1:
                raise ConfigError("--threads must be positive")
            print(
                f"Running {len(suite.scenarios)} benchmark scenarios"
                + (f" with requested device {args.device}" if args.device else "")
                + "...",
                file=sys.stderr,
                flush=True,
            )
            with _thread_environment(args.threads):
                run_dir, executions = execute_run(
                    suite, args.output, on_scenario_done=_print_progress
                )
            generate_report(run_dir)
            if args.json:
                print(
                    json.dumps(
                        {
                            "suite": suite.name,
                            "mode": "timed_trials",
                            "run_dir": str(run_dir),
                            "scenarios": [
                                result.model_dump(mode="json") for result in executions
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(format_console_summary(run_dir))
            if any(run.status != "completed" for run in executions):
                return 1
    except (ValueError, OSError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
