"""Retriever protocol shared by BM25, dense, and hybrid implementations.

A retriever is a stateful object that has been bound to a corpus (via `build`
or `load`) and can answer `search(query, top_k)` calls. We deliberately keep
the surface area small: building the index and serving queries are the only
concerns. Latency measurement and stratification live one layer up in
`src/eval.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ScoredDoc:
    """A single ranked retrieval result."""

    doc_id: str
    score: float


class Retriever(Protocol):
    """All retrievers expose the same `search` shape so eval is uniform."""

    name: str

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        """Return the top_k highest-scoring docs, descending by score."""
        ...
