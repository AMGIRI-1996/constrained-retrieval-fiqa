"""Cross-encoder re-ranker.

Wraps an already-built first-stage retriever and re-scores its top-N candidates
with a CPU-friendly cross-encoder. We use this as an *ablation row*, not a
serve-path component, because cross-encoder inference on CPU costs O(N * 50ms)
per query — at N=50 that's already 4-5x the latency budget.
"""

from __future__ import annotations

import logging

from src.retrieval.base import Retriever, ScoredDoc

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(
        self,
        first_stage: Retriever,
        corpus: dict[str, str],
        *,
        rerank_top_n: int = 50,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.first_stage = first_stage
        self.corpus = corpus
        self.rerank_top_n = rerank_top_n
        self.model_name = model_name
        self.name = f"{first_stage.name}+xenc{rerank_top_n}"
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        logger.info("loading cross-encoder %s", self.model_name)
        self._model = CrossEncoder(self.model_name, device="cpu")

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        self._ensure_model()
        candidates = self.first_stage.search(query, self.rerank_top_n)
        if not candidates:
            return []
        pairs = [[query, self.corpus.get(c.doc_id, "")] for c in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)
        rescored = [
            ScoredDoc(doc_id=c.doc_id, score=float(s))
            for c, s in zip(candidates, scores)
        ]
        rescored.sort(key=lambda d: (-d.score, d.doc_id))
        return rescored[:top_k]
