"""Pure functions for combining ranked lists from multiple retrievers.

Kept separate from the hybrid retriever class so they can be unit-tested in
isolation. Two fusion strategies are supported:

  * Reciprocal Rank Fusion (RRF) — parameter-free aside from the smoothing
    constant `k`. Robust to score-scale mismatch between retrievers, which is
    the actual problem with naive linear combination of BM25 (unbounded) and
    cosine (bounded in [-1, 1]).

  * Linear interpolation with min-max normalisation per query. Included as an
    ablation; `alpha` is the BM25 weight in [0, 1].

Both functions return descending-by-score lists.
"""

from __future__ import annotations

from src.retrieval.base import ScoredDoc


def rrf_fuse(
    bm25_results: list[ScoredDoc],
    dense_results: list[ScoredDoc],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[ScoredDoc]:
    """Reciprocal Rank Fusion of two ranked lists.

    Score for a doc d = sum over retrievers of `1 / (k + rank_d)`. We use 1-based
    ranks because that's the canonical RRF formulation (Cormack et al. 2009).
    Docs missing from a list contribute 0 from that side. Ties in the input
    score are broken by input order (stable).
    """
    fused: dict[str, float] = {}
    for results in (bm25_results, dense_results):
        for rank, doc in enumerate(results, start=1):
            fused[doc.doc_id] = fused.get(doc.doc_id, 0.0) + 1.0 / (k + rank)

    # Tiebreak by doc_id (ascending) so the ranking is reproducible *and*
    # matches the convention pytrec_eval / trec_eval use. RRF produces a small
    # number of distinct score values, so ties are common — without an explicit
    # tiebreak our MRR diverges from pytrec_eval's by ~1e-3.
    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    if top_k is not None:
        ranked = ranked[:top_k]
    return [ScoredDoc(doc_id=d, score=s) for d, s in ranked]


def _min_max_normalise(results: list[ScoredDoc]) -> dict[str, float]:
    if not results:
        return {}
    scores = [d.score for d in results]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    if span == 0:
        # All-equal scores: normalising would divide by zero. Treat them all
        # as max-confidence from this retriever; downstream interpolation will
        # still differentiate based on the other retriever.
        return {d.doc_id: 1.0 for d in results}
    return {d.doc_id: (d.score - lo) / span for d in results}


def linear_fuse(
    bm25_results: list[ScoredDoc],
    dense_results: list[ScoredDoc],
    *,
    alpha: float = 0.5,
    top_k: int | None = None,
) -> list[ScoredDoc]:
    """Linear interpolation: score(d) = alpha * bm25_norm(d) + (1-alpha) * dense_norm(d).

    Each retriever's scores are min-max normalised over its own returned set
    before interpolation. This is the cheapest cross-retriever calibration that
    handles BM25 (unbounded, corpus-dependent) being interpolated with cosine
    similarity (bounded in [-1, 1]). Without normalisation the interpolation is
    dominated by whichever retriever happens to produce larger raw numbers.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    bm25_norm = _min_max_normalise(bm25_results)
    dense_norm = _min_max_normalise(dense_results)

    fused: dict[str, float] = {}
    for doc_id, score in bm25_norm.items():
        fused[doc_id] = fused.get(doc_id, 0.0) + alpha * score
    for doc_id, score in dense_norm.items():
        fused[doc_id] = fused.get(doc_id, 0.0) + (1.0 - alpha) * score

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    if top_k is not None:
        ranked = ranked[:top_k]
    return [ScoredDoc(doc_id=d, score=s) for d, s in ranked]
