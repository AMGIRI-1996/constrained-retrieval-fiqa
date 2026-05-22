"""IR metrics implemented from scratch so they can be unit-tested.

We keep these pure (no I/O, no dependencies on retriever objects) and validate
them against pytrec_eval on a real run before trusting the numbers.
"""

from __future__ import annotations

from collections.abc import Iterable

from src.retrieval.base import ScoredDoc


def recall_at_k(ranked: Iterable[ScoredDoc], gold: set[str], k: int) -> float:
    """Fraction of gold docs that appear in the top-k.

    With binary relevance and the BEIR convention of "any relevant doc in top-k
    counts", this is `|gold ∩ top_k| / |gold|`. Returns 0.0 when `gold` is empty
    so callers can safely average across queries without special-casing.
    """
    if not gold:
        return 0.0
    top = [d.doc_id for d in list(ranked)[:k]]
    hits = sum(1 for doc_id in top if doc_id in gold)
    return hits / len(gold)


def reciprocal_rank(ranked: Iterable[ScoredDoc], gold: set[str]) -> float:
    """1 / rank of the first gold doc in the result list, or 0 if none present."""
    for rank, doc in enumerate(ranked, start=1):
        if doc.doc_id in gold:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile. q in [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac
