"""ResultComparator for exact binary anomaly labels.

The core checks result semantics and identity presence. This comparator owns
shape, binary value validity and ordered identity equality.
"""

from __future__ import annotations

import numpy as np

from benchmarks.contracts import (
    ComparisonContext,
    ComparisonVerdict,
    ResultArtifact,
)


def compare_labels(
    reference: ResultArtifact,
    candidate: ResultArtifact,
    context: ComparisonContext,
) -> ComparisonVerdict:
    left = np.asarray(reference.payload)
    right = np.asarray(candidate.payload)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        return ComparisonVerdict("fail", "Different or invalid label shapes")
    if not left.size:
        return ComparisonVerdict("inconclusive", "No evaluation observations")
    if not np.isin(left, [0, 1]).all() or not np.isin(right, [0, 1]).all():
        return ComparisonVerdict("fail", "Labels must be binary")
    if reference.identities is not None or candidate.identities is not None:
        ref_ids = np.asarray(reference.identities)
        cand_ids = np.asarray(candidate.identities)
        if (
            ref_ids.shape != left.shape
            or cand_ids.shape != right.shape
            or not np.array_equal(ref_ids, cand_ids)
            or len(set(ref_ids.tolist())) != len(ref_ids)
        ):
            return ComparisonVerdict("fail", "Invalid or different observation IDs")
    count = int(np.count_nonzero(left != right))
    return ComparisonVerdict(
        "fail" if count else "pass",
        "Different predicted labels" if count else None,
        {"observations": int(left.size), "mismatches": count},
    )
