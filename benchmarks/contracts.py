"""Domain-independent data and execution contracts for benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol


class UnsupportedExecutionError(RuntimeError):
    """The requested operation cannot run with the available backend or device."""


def _readonly_mapping(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Freeze mapping keys without copying potentially large data values."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    if any(not isinstance(key, str) or not key.strip() for key in value):
        raise ValueError(f"{name} keys must be non-empty strings")
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class DatasetMetadata:
    """Reproducible dataset provenance, independent of the data domain.

    Parameters
    ----------
    dataset_id : str
        Identifier of the dataset.
    source : str
        Data origin (repository, generator or external source).
    version : str
        Version or reproducible snapshot identifier, including a generator
        version and seed for synthetic datasets where needed.
    split_protocol : str
        How named partitions were obtained; no split is inferred by the core.
    data_semantics : str
        Meaning of one observation, e.g. a document, event or graph node.
    label_protocol : str
        How targets were obtained, or an explicit statement that none exist.
    train_usage : str
        Allowed use of training data and labels; in particular, whether
        evaluation labels may be accessed during fitting.
    domain : str or None, optional
        Descriptive tag, never used for dispatch by the benchmark core.
    properties : Mapping[str, Any], optional
        Domain-specific information such as shape or sequence length.
    """

    dataset_id: str
    source: str
    version: str
    split_protocol: str
    data_semantics: str
    label_protocol: str
    train_usage: str
    domain: str | None = None
    properties: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "dataset_id",
            "source",
            "version",
            "split_protocol",
            "data_semantics",
            "label_protocol",
            "train_usage",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.domain is not None and (
            not isinstance(self.domain, str) or not self.domain.strip()
        ):
            raise ValueError("domain must be a non-empty string or None")
        object.__setattr__(
            self, "properties", _readonly_mapping(self.properties, "properties")
        )


@dataclass(frozen=True)
class DatasetBundle:
    """Named partitions, optional labels and an explicit dataset contract.

    Parameters
    ----------
    splits : Mapping[str, Any]
        Named partitions. At least one is required; no universal train/test
        split, label shape or data representation is imposed.
    metadata : DatasetMetadata
        Required provenance and rules for interpreting and using the data.
    targets : Mapping[str, Any], optional
        Labels or reference targets, with keys defined by the provider.

    Notes
    -----
    Only the mapping structure is frozen and copied. Its values remain shared,
    potentially mutable domain objects: neither arrays nor graphs are deep
    copied. Workloads must not mutate shared data; mutable operations must
    prepare trial-owned state or a domain-specific copy in ``prepare()``.
    """

    splits: Mapping[str, Any]
    metadata: DatasetMetadata
    targets: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, DatasetMetadata):
            raise TypeError("metadata must be DatasetMetadata")
        splits = _readonly_mapping(self.splits, "splits")
        if not splits:
            raise ValueError("splits must contain at least one partition")
        targets = _readonly_mapping(self.targets, "targets")
        object.__setattr__(self, "splits", splits)
        object.__setattr__(self, "targets", targets)


class DatasetProvider(Protocol):
    """Load an explicitly partitioned dataset with reproducible provenance."""

    def load(self, params: Mapping[str, Any]) -> DatasetBundle:
        """Load or generate data without silently inventing a split."""
        ...


@dataclass(frozen=True)
class ResultArtifact:
    """Observable result of a workload, independent of its data domain.

    Parameters
    ----------
    payload : Any
        Final user-visible value; not necessarily JSON-serializable.
    semantics : str
        Meaning of the result, e.g. ``binary_labels`` or ``anomaly_map``.
    identities : Any, optional
        Observation identifiers for domain-specific result alignment.
    metadata : Mapping[str, Any], optional
        Additional diagnostic information.
    """

    payload: Any
    semantics: str
    identities: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class SubjectProvider(Protocol):
    """Factory of independent subjects, with no ML-library assumptions."""

    def create(self, params: Mapping[str, Any], *, seed: int | None) -> Any:
        """Construct a fresh subject for a trial."""
        ...


@dataclass(frozen=True)
class PhaseCapabilities:
    """Workload guarantees relevant to safe repeated measurements.

    Parameters
    ----------
    readonly : bool, optional
        Execute and output leave prepared state unchanged, permitting reuse.
    cumulative : bool, optional
        Intentionally allow consecutive operations on shared mutable state.
    sync_required : bool, optional
        Device work is asynchronous and requires a workload sync hook.
    snapshot_restore : bool, optional
        Workload guarantees that restoring a captured prepared state is
        equivalent to a freshly prepared state for this phase.
    """

    readonly: bool = False
    cumulative: bool = False
    sync_required: bool = False
    snapshot_restore: bool = False

    def __post_init__(self) -> None:
        """Reject truthy non-booleans that could authorize unsafe state reuse."""
        for name in ("readonly", "cumulative", "sync_required", "snapshot_restore"):
            # Exact type identity is required for untrusted capability flags.
            if type(getattr(self, name)) is not bool:  # noqa: E721
                raise TypeError(f"PhaseCapabilities.{name} must be bool")


# ---------- Optional


class DescribingWorkload(Protocol):
    """Optional, explicit declaration of guarantees for named phases.

    Return a mapping from non-empty phase names to PhaseCapabilities. Every
    entry must be valid; unsupported/undeclared phases receive no guarantees.
    The engine never infers read-only, snapshot, or cumulative behavior from
    the phase name or a method's mere existence. The description must be
    side-effect-free and consistent across workload instances of a scenario.
    The resolved workload parameters are supplied so that guarantees can depend
    on the declared execution configuration. This hook runs outside timing.
    """

    def describe(self, params: Mapping[str, Any]) -> Mapping[str, PhaseCapabilities]:
        ...


class SnapshotWorkload(Protocol):
    """Optional hooks, usable only when describe() declares snapshot_restore.

    snapshot() captures reusable state; restore() resets the same prepared
    object in place. Both run outside the measured interval.
    """

    def snapshot(self, prepared: Any) -> Any:
        ...

    def restore(self, prepared: Any, snapshot: Any) -> None:
        ...


class VerifyingWorkload(Protocol):
    """Optional functional evidence derived from live trial state.

    Called only by the untimed functional run, after execute/output and
    before cleanup. For example, verify fit by predicting on held-out data.
    The returned artifact must remain valid after cleanup.
    """

    def verification_output(
        self, phase: str, prepared: Any, result: ResultArtifact
    ) -> ResultArtifact:
        ...


class SynchronizingWorkload(Protocol):
    """Optional barrier for queued accelerator work.

    synchronize() blocks until work completes. Timing includes the
    synchronization after execute+output, but not the one before it.
    """

    def synchronize(self, prepared: Any) -> None:
        ...


# ----------


class BenchmarkWorkload(Protocol):
    """Define trial setup, user-visible operation and resource cleanup.

    The object returned by ``prepare`` is opaque to the execution engine.
    Trial-specific mutable state belongs in that object, not in fields shared
    by consecutive trials. Workloads own domain-specific transformations.
    Only prepare/execute/output/cleanup are mandatory. Optional features
    have separate static Protocols: DescribingWorkload, SnapshotWorkload,
    SynchronizingWorkload and VerifyingWorkload. A describe() declaration is
    required to authorize read-only reuse, cumulative operation or snapshot
    restoration; simply implementing a hook is never sufficient. Missing
    declarations express an absence of guarantees, not permission to infer them.

    Workloads are trusted code. Declarations authorize state reuse; the
    engine cannot prove their semantic correctness.
    """

    def prepare(
        self, subject: Any, data: DatasetBundle, phase: str, params: Mapping[str, Any]
    ) -> Any:
        """Prepare the initial state for the requested phase."""
        ...

    def execute(self, phase: str, prepared: Any) -> Any:
        """Run the phase using its prepared state."""
        ...

    def output(self, outcome: Any) -> ResultArtifact:
        """Return a result that remains valid after cleanup of trial state."""
        ...

    def cleanup(self, prepared: Any) -> None:
        """Release resources acquired for a successfully prepared trial."""
        ...


ComparisonStatus = Literal["pass", "fail", "not_applicable", "inconclusive"]


@dataclass(frozen=True)
class ComparisonContext:
    """Context shared by both sides of a result comparison.

    Parameters
    ----------
    phase : str
        Operation whose final results are being compared.
    parameters : Mapping[str, Any], optional
        Comparator-specific settings such as numerical tolerances.
    """

    phase: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComparisonVerdict:
    """Verdict for one declared notion of result equivalence.

    Parameters
    ----------
    status : ComparisonStatus
        Whether equivalence was established, rejected, or not determined.
    reason : str or None, optional
        Human-readable explanation, especially for non-passing results.
    details : Mapping[str, Any], optional
        Diagnostic values; not used as the primary correctness criterion.
    """

    status: ComparisonStatus
    reason: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


class ResultComparator(Protocol):
    """Check final results, including observation identity and alignment.

    Implementations must verify the shape or structure of the payload and
    the alignment of any observation identities before returning ``pass``.
    In particular, numerical comparators must not accept NumPy broadcasting
    as evidence that differently shaped outputs are equivalent.
    """

    def compare(
        self,
        reference: ResultArtifact,
        candidate: ResultArtifact,
        context: ComparisonContext,
    ) -> ComparisonVerdict:
        """Compare a reference output against a candidate output."""
        ...
