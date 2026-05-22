"""Unit tests for stratification helpers and metric edge cases.

The bench layer's bucket boundaries are the kind of off-by-one risk that
unit tests catch better than integration eval.
"""

from __future__ import annotations

import pytest

from src.bench import gold_in_long_docs, long_doc_threshold, query_length_bucket
from src.metrics import mean, percentile, recall_at_k, reciprocal_rank
from src.retrieval.base import ScoredDoc


def _sd(doc_id: str, score: float = 0.0) -> ScoredDoc:
    return ScoredDoc(doc_id=doc_id, score=score)


# ---------------------------------------------------------------------------
# Query-length bucketing
# ---------------------------------------------------------------------------


def test_query_length_bucket_short_boundary() -> None:
    """4 tokens is short; 5 tokens is medium (lower bound is inclusive)."""
    assert query_length_bucket("a b c d") == "short"
    assert query_length_bucket("a b c d e") == "medium"


def test_query_length_bucket_medium_boundary() -> None:
    """15 tokens is medium; 16 tokens is long (upper bound is inclusive)."""
    assert query_length_bucket(" ".join(["x"] * 15)) == "medium"
    assert query_length_bucket(" ".join(["x"] * 16)) == "long"


def test_query_length_bucket_handles_extra_whitespace() -> None:
    """str.split() collapses multiple spaces; bucketing must still work."""
    assert query_length_bucket("  hello   world  ") == "short"


def test_query_length_bucket_empty_query_is_short() -> None:
    """An empty query has 0 tokens, so it falls into 'short'."""
    assert query_length_bucket("") == "short"


# ---------------------------------------------------------------------------
# Long-doc threshold and gold-doc bucketing
# ---------------------------------------------------------------------------


def test_long_doc_threshold_is_90th_percentile_of_token_counts() -> None:
    """With 10 docs of lengths 1..10, the 90th percentile is the 9-token doc."""
    corpus = {str(i): " ".join(["w"] * i) for i in range(1, 11)}
    assert long_doc_threshold(corpus) == 9


def test_gold_in_long_docs_true_when_any_gold_passage_is_long() -> None:
    corpus = {"d1": "tiny", "d2": " ".join(["w"] * 100)}
    qrels = {"q1": {"d1": 1, "d2": 1}}
    assert gold_in_long_docs("q1", qrels, corpus, threshold=50) is True


def test_gold_in_long_docs_false_when_no_gold_meets_threshold() -> None:
    corpus = {"d1": "tiny", "d2": "also tiny"}
    qrels = {"q1": {"d1": 1, "d2": 1}}
    assert gold_in_long_docs("q1", qrels, corpus, threshold=50) is False


def test_gold_in_long_docs_handles_missing_qrel() -> None:
    """A query with no qrels is not 'in long docs'."""
    corpus = {"d1": "x"}
    assert gold_in_long_docs("nope", {}, corpus, threshold=10) is False


# ---------------------------------------------------------------------------
# Metric edge cases
# ---------------------------------------------------------------------------


def test_recall_at_k_no_gold_returns_zero() -> None:
    """No gold passages: 0/0 is undefined; we return 0 by convention so callers
    can average across queries without special-casing."""
    assert recall_at_k([_sd("a"), _sd("b")], set(), k=10) == 0.0


def test_recall_at_k_partial_hits() -> None:
    ranked = [_sd("a"), _sd("b"), _sd("c"), _sd("d")]
    gold = {"a", "z", "y"}
    # Only 'a' is in top-3, |gold|=3, so 1/3.
    assert recall_at_k(ranked, gold, k=3) == pytest.approx(1 / 3)


def test_recall_at_k_truncates_to_top_k() -> None:
    """A gold doc just outside top_k must not be counted."""
    ranked = [_sd("a"), _sd("b"), _sd("c"), _sd("d"), _sd("gold")]
    gold = {"gold"}
    assert recall_at_k(ranked, gold, k=4) == 0.0
    assert recall_at_k(ranked, gold, k=5) == 1.0


def test_reciprocal_rank_is_one_over_first_hit_rank() -> None:
    ranked = [_sd("a"), _sd("b"), _sd("c"), _sd("d")]
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)


def test_reciprocal_rank_no_hit_returns_zero() -> None:
    ranked = [_sd("a"), _sd("b")]
    assert reciprocal_rank(ranked, {"z"}) == 0.0


def test_percentile_linear_interpolation_p95() -> None:
    """With 100 values 1..100 (n=100), pos = 0.95 * (n-1) = 94.05, so
    the p95 is vals[94] + 0.05 * (vals[95] - vals[94]) = 95.05."""
    vals = list(range(1, 101))
    assert percentile(vals, 95) == pytest.approx(95.05, abs=0.01)


def test_percentile_handles_singletons_and_empties() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 99) == 42.0


def test_mean_handles_empty() -> None:
    assert mean([]) == 0.0
