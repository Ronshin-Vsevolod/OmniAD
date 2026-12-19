"""Execute workload operations with explicit setup and cleanup boundaries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any

from benchmarks.contracts import (
    BenchmarkWorkload,
    DatasetBundle,
    ResultArtifact,
    SubjectProvider,
)


def execute_prepared(
    workload: BenchmarkWorkload, phase: str, prepared: Any
) -> ResultArtifact:
    """Run the complete user-visible operation on prepared state.

    Parameters
    ----------
    workload : BenchmarkWorkload
        Workload implementing the phase.
    phase : str
        Name of the requested operation.
    prepared : Any
        State returned by ``workload.prepare``.

    Returns
    -------
    ResultArtifact
        Final result, including any necessary output transformation.

    Notes
    -----
    The measurement strategy times this entire function, including
    potentially expensive ``workload.output`` processing.
    """
    outcome = workload.execute(phase, prepared)
    result = workload.output(outcome)
    if not isinstance(result, ResultArtifact):
        raise TypeError("workload.output() must return ResultArtifact")
    return result


@contextmanager
def prepared_trial(
    provider: SubjectProvider,
    workload: BenchmarkWorkload,
    data: DatasetBundle,
    *,
    phase: str,
    subject_params: Mapping[str, Any],
    workload_params: Mapping[str, Any],
    seed: int | None = None,
) -> Iterator[Any]:
    """Own the initial state and cleanup of one independent trial.

    Setup runs before yielding the opaque prepared state. The measurement
    strategy times ``execute_prepared()`` inside this context without
    including setup or cleanup. The caller must respect phase state semantics:
    repeated executions on the same prepared state are not automatically safe.

    Top-level parameter mappings are read-only copies; their nested values and
    dataset objects must not be mutated by providers or workloads. A failed
    ``prepare()`` must clean its own partially allocated resources.
    """
    subject_config = MappingProxyType(dict(subject_params))
    workload_config = MappingProxyType(dict(workload_params))
    subject = provider.create(subject_config, seed=seed)
    prepared = workload.prepare(subject, data, phase, workload_config)
    try:
        yield prepared
    except BaseException as operation_error:
        try:
            workload.cleanup(prepared)
        except BaseException as cleanup_error:
            raise operation_error from cleanup_error
        raise
    else:
        workload.cleanup(prepared)


def run_trial(
    provider: SubjectProvider,
    workload: BenchmarkWorkload,
    data: DatasetBundle,
    *,
    phase: str,
    subject_params: Mapping[str, Any],
    workload_params: Mapping[str, Any],
    seed: int | None = None,
) -> ResultArtifact:
    """Execute one trial with a fresh subject and guaranteed cleanup.

    Parameters
    ----------
    provider : SubjectProvider
        Factory producing a new subject for every invocation.
    workload : BenchmarkWorkload
        Defines the operation, its initial state and cleanup.
    data : DatasetBundle
        Shared dataset with explicit provenance. A workload must leave its
        contained objects unchanged or prepare trial-owned mutable state.
    phase : str
        Requested workload phase, such as ``fit`` or ``predict``.
    subject_params : Mapping[str, Any]
        Parameters used to create the subject; top-level keys are protected.
    workload_params : Mapping[str, Any]
        Parameters used to prepare the phase; top-level keys are protected.
    seed : int or None, optional
        Seed passed to the subject factory.

    Returns
    -------
    ResultArtifact
        Functional evidence for this trial (the ordinary user-visible
        result unless a verification hook supplies different evidence).

    Notes
    -----
    This function always constructs a fresh subject and prepared state; it
    does not reuse a fitted model or stream cursor between trials. Input
    mappings are shallowly copied and made read-only at the top level; their
    nested values must be treated as shared data by the provider/workload.
    No measurements are taken here. An optional verification_output hook
    derives functional evidence while the prepared state is still alive.
    ``prepare`` must clean up partial state if it raises. If execution and
    cleanup both fail, the execution error
    takes precedence and the cleanup error is chained for diagnosis.
    """
    with prepared_trial(
        provider,
        workload,
        data,
        phase=phase,
        subject_params=subject_params,
        workload_params=workload_params,
        seed=seed,
    ) as prepared:
        result = execute_prepared(workload, phase, prepared)
        absent = object()
        verify = getattr(workload, "verification_output", absent)
        if verify is not absent:
            if not callable(verify):
                raise TypeError("workload.verification_output must be callable")
            result = verify(phase, prepared, result)
            if not isinstance(result, ResultArtifact):
                raise TypeError("verification_output() must return ResultArtifact")
        return result
