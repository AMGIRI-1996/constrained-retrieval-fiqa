"""Unit tests for the fusion functions.

These are the trickiest pure functions in the codebase — score-scale handling,
tie-breaking, missing-doc semantics. Worth testing in isolation rather than
relying on the integration eval to catch regressions.
"""

from __future__ import annotations

import pytest

from src.retrieval.base import ScoredDoc
from src.retrieval.fusion import linear_fuse, rrf_fuse


def _sd(doc_id: str, score: float) -> ScoredDoc:
    return ScoredDoc(doc_id=doc_id, score=score)


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------


def test_rrf_doc_ranked_first_in_both_lists_wins() -> None:
    """If a doc is rank-1 in both lists it must come out on top."""
    bm25 = [_sd("a", 10.0), _sd("b", 5.0)]
    dense = [_sd("a", 0.9), _sd("c", 0.7)]
    fused = rrf_fuse(bm25, dense, k=60, top_k=3)
    assert fused[0].doc_id == "a"
    # 'a' got 1/61 + 1/61 = 0.03278... larger than any single-list score.
    assert fused[0].score == pytest.approx(2 / 61)


def test_rrf_score_is_monotonic_in_rank() -> None:
    """Within a single retriever, an earlier doc must score higher than a later one."""
    bm25 = [_sd("a", 10.0), _sd("b", 9.0), _sd("c", 8.0)]
    dense: list[ScoredDoc] = []
    fused = rrf_fuse(bm25, dense, k=60)
    scores = [d.score for d in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_handles_disjoint_lists() -> None:
    """Docs that appear in only one list still rank, but below docs that overlap."""
    bm25 = [_sd("a", 10.0), _sd("b", 5.0)]
    dense = [_sd("c", 0.9), _sd("d", 0.7)]
    fused = rrf_fuse(bm25, dense, k=60)
    # Four distinct docs, all unique. Ranks: 1 in their own list only.
    assert {d.doc_id for d in fused} == {"a", "b", "c", "d"}
    # Top-of-each-list pair ('a' and 'c') tie at 1/(60+1).
    top_two_scores = sorted([d.score for d in fused], reverse=True)[:2]
    assert top_two_scores[0] == pytest.approx(1 / 61)
    assert top_two_scores[1] == pytest.approx(1 / 61)


def test_rrf_top_k_truncation() -> None:
    bm25 = [_sd(str(i), float(100 - i)) for i in range(10)]
    dense = [_sd(str(i), 1.0 / (i + 1)) for i in range(10)]
    fused = rrf_fuse(bm25, dense, k=60, top_k=3)
    assert len(fused) == 3


def test_rrf_tiebreak_is_deterministic_by_doc_id() -> None:
    """Equal-score docs must come out in ascending doc_id order so reruns are stable."""
    bm25 = [_sd("z", 10.0), _sd("a", 9.0)]
    dense = [_sd("a", 0.9), _sd("z", 0.8)]
    fused1 = rrf_fuse(bm25, dense, k=60)
    # Run again with reversed input order to confirm tiebreak isn't stable-on-input.
    fused2 = rrf_fuse(bm25[::-1], dense[::-1], k=60)
    assert [d.doc_id for d in fused1] == [d.doc_id for d in fused2]


def test_rrf_empty_inputs() -> None:
    assert rrf_fuse([], [], k=60) == []
    fused = rrf_fuse([_sd("a", 1.0)], [], k=60)
    assert [d.doc_id for d in fused] == ["a"]


# ---------------------------------------------------------------------------
# Linear interpolation
# ---------------------------------------------------------------------------


def test_linear_alpha_zero_is_dense_only() -> None:
    """alpha=0 should rank by dense scores alone."""
    bm25 = [_sd("a", 100.0), _sd("b", 1.0)]
    dense = [_sd("b", 0.9), _sd("a", 0.1)]
    fused = linear_fuse(bm25, dense, alpha=0.0)
    assert [d.doc_id for d in fused] == ["b", "a"]


def test_linear_alpha_one_is_bm25_only() -> None:
    bm25 = [_sd("a", 100.0), _sd("b", 1.0)]
    dense = [_sd("b", 0.9), _sd("a", 0.1)]
    fused = linear_fuse(bm25, dense, alpha=1.0)
    assert [d.doc_id for d in fused] == ["a", "b"]


def test_linear_normalisation_handles_score_scale_mismatch() -> None:
    """BM25 (large unbounded) and cosine (in [-1,1]) must be on equal footing."""
    bm25 = [_sd("a", 1000.0), _sd("b", 10.0)]
    dense = [_sd("a", 0.1), _sd("b", 0.9)]
    # alpha=0.5: with normalisation, bm25 picks 'a' (1.0 vs 0.0),
    # dense picks 'b' (1.0 vs 0.0). Sum is identical -> tiebreak by doc_id.
    fused = linear_fuse(bm25, dense, alpha=0.5)
    assert {d.doc_id for d in fused} == {"a", "b"}
    # Both should score the same (0.5) post-normalisation.
    assert fused[0].score == pytest.approx(fused[1].score)


def test_linear_alpha_out_of_range_raises() -> None:
    with pytest.raises(ValueError):
        linear_fuse([], [], alpha=1.5)
    with pytest.raises(ValueError):
        linear_fuse([], [], alpha=-0.1)


def test_linear_handles_all_equal_scores() -> None:
    """Min-max normalisation must not divide by zero on a constant-score list."""
    bm25 = [_sd("a", 5.0), _sd("b", 5.0)]
    dense = [_sd("a", 0.9), _sd("c", 0.7)]
    fused = linear_fuse(bm25, dense, alpha=0.5)
    # Should not raise; 'a' should win (rank 1 in both, dense-side max).
    assert fused[0].doc_id == "a"


def test_linear_top_k_truncation() -> None:
    bm25 = [_sd(str(i), float(100 - i)) for i in range(10)]
    dense = [_sd(str(i), 1.0 / (i + 1)) for i in range(10)]
    fused = linear_fuse(bm25, dense, alpha=0.3, top_k=5)
    assert len(fused) == 5
