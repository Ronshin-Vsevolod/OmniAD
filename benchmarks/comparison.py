"""Compare the final outputs of independent benchmark trials."""

from __future__ import annotations

from benchmarks.contracts import (
    ComparisonContext,
    ComparisonVerdict,
    ResultArtifact,
    ResultComparator,
)

_STATUSES = frozenset({"pass", "fail", "not_applicable", "inconclusive"})


def compare_results(
    reference: ResultArtifact,
    candidate: ResultArtifact,
    comparator: ResultComparator,
    *,
    context: ComparisonContext,
) -> ComparisonVerdict:
    """Apply an explicit comparison policy to completed trial results.

    Parameters
    ----------
    reference : ResultArtifact
        Final result produced by the reference pipeline.
    candidate : ResultArtifact
        Final result produced by the candidate pipeline.
    comparator : ResultComparator
        Domain-specific comparison of values and observation identities.
    context : ComparisonContext
        Phase and comparison parameters.

    Returns
    -------
    ComparisonVerdict
        Explicit verdict under the supplied comparator's policy. The
        comparator is responsible for validating payload compatibility.

    Notes
    -----
    This function does not compare intermediate scores, align observations,
    or assume an array representation. An explicit comparator owns the
    rules for checking payloads and any non-null observation identities.
    """
    if reference.semantics != candidate.semantics:
        return ComparisonVerdict(
            status="inconclusive",
            reason=(
                "Different result semantics: "
                f"{reference.semantics!r} vs {candidate.semantics!r}"
            ),
        )

    if (reference.identities is None) != (candidate.identities is None):
        return ComparisonVerdict(
            status="inconclusive",
            reason="Only one result provides observation identities",
        )

    verdict = comparator.compare(reference, candidate, context)
    if not isinstance(verdict, ComparisonVerdict):
        raise TypeError("ResultComparator must return ComparisonVerdict")
    if verdict.status not in _STATUSES:
        raise ValueError(f"Unknown comparison status: {verdict.status!r}")
    return verdict
