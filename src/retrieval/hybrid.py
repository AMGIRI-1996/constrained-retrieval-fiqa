"""Hybrid retriever — runs BM25 and dense, then fuses.

The hybrid retriever holds references to two already-built retrievers; it
doesn't re-build their indexes. The fusion strategy and candidate-pool size
per branch are constructor arguments so the same class powers both the chosen
operating point (RRF, top-100 each) and the linear-interpolation ablation.
"""

from __future__ import annotations

from typing import Literal

from src.config import DEFAULT_CANDIDATES_PER_RETRIEVER, DEFAULT_RRF_K
from src.retrieval.base import Retriever, ScoredDoc
from src.retrieval.fusion import linear_fuse, rrf_fuse

FusionStrategy = Literal["rrf", "linear"]


class HybridRetriever:
    """BM25 + dense, fused via RRF (default) or linear interpolation."""

    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        *,
        fusion: FusionStrategy = "rrf",
        candidates_per_retriever: int = DEFAULT_CANDIDATES_PER_RETRIEVER,
        rrf_k: int = DEFAULT_RRF_K,
        linear_alpha: float = 0.5,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.fusion = fusion
        self.candidates = candidates_per_retriever
        self.rrf_k = rrf_k
        self.linear_alpha = linear_alpha

        if fusion == "rrf":
            self.name = f"hybrid_rrf_k{rrf_k}_c{candidates_per_retriever}"
        elif fusion == "linear":
            self.name = f"hybrid_linear_a{linear_alpha:g}_c{candidates_per_retriever}"
        else:
            raise ValueError(f"unknown fusion strategy: {fusion!r}")

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        bm25_hits = self.bm25.search(query, self.candidates)
        dense_hits = self.dense.search(query, self.candidates)
        if self.fusion == "rrf":
            return rrf_fuse(bm25_hits, dense_hits, k=self.rrf_k, top_k=top_k)
        return linear_fuse(bm25_hits, dense_hits, alpha=self.linear_alpha, top_k=top_k)
