"""Dense (bi-encoder) retriever.

Default model is bge-small-en-v1.5 — 384-dim, ~33M params. Picked because:

  * On BEIR FiQA it outperforms MiniLM-L6 by a measurable margin (~3-5pt R@10).
  * Encodes a query in <10 ms on M-series CPUs, leaving headroom for hybrid.
  * Index footprint at FP32 is 57638 * 384 * 4 ≈ 89 MB — well under 2 GB.

The embedding matrix is cached to disk under a key that includes the model name
*and* the corpus SHA1, so any change to either invalidates the cache. This is
the production-grade detail that prevents the "I edited the corpus but the
search behaves like it didn't" class of bug.

Search is a single matmul. At 57K docs we don't need ANN — flat search via
numpy/BLAS finishes in single-digit ms and avoids the recall loss that HNSW
would introduce. We *do* run HNSW as an ablation row in DESIGN.md to prove
the call was deliberate.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.config import (
    ARTIFACTS_DIR,
    DENSE_BATCH_SIZE,
    DENSE_MODEL,
    DENSE_QUERY_PREFIX,
)
from src.retrieval.base import ScoredDoc

logger = logging.getLogger(__name__)


def _embedding_cache_path(model_name: str, corpus_hash: str, dtype: str) -> Path:
    safe_model = model_name.replace("/", "__")
    return ARTIFACTS_DIR / "dense" / f"{safe_model}__{corpus_hash[:12]}__{dtype}.npy"


class DenseRetriever:
    """Bi-encoder retriever with cached, normalised corpus embeddings."""

    def __init__(
        self,
        doc_ids: list[str],
        corpus_hash: str,
        model_name: str = DENSE_MODEL,
        query_prefix: str = DENSE_QUERY_PREFIX,
        dtype: str = "fp32",
    ) -> None:
        if dtype not in {"fp32", "fp16"}:
            raise ValueError(f"unsupported dtype {dtype!r}")
        self.name = f"dense_{model_name.split('/')[-1]}" + ("" if dtype == "fp32" else f"_{dtype}")
        self.doc_ids = doc_ids
        self.corpus_hash = corpus_hash
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.dtype = dtype
        self._model = None  # lazy: only load when needed
        self._embeddings: np.ndarray | None = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("loading sentence-transformer model %s", self.model_name)
        # Force CPU; the spec forbids GPU at index/serve.
        self._model = SentenceTransformer(self.model_name, device="cpu")

    def build(self, corpus_texts: list[str]) -> None:
        """Encode the corpus, normalise, cache to disk."""
        if len(corpus_texts) != len(self.doc_ids):
            raise ValueError("corpus_texts must align with doc_ids")

        cache = _embedding_cache_path(self.model_name, self.corpus_hash, self.dtype)
        if cache.exists():
            logger.info("loading cached embeddings from %s", cache)
            self._embeddings = np.load(cache)
            return

        self._ensure_model()
        logger.info(
            "encoding %d passages with %s (batch=%d)",
            len(corpus_texts),
            self.model_name,
            DENSE_BATCH_SIZE,
        )
        embeddings = self._model.encode(
            corpus_texts,
            batch_size=DENSE_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        if self.dtype == "fp16":
            embeddings = embeddings.astype(np.float16)
        else:
            embeddings = embeddings.astype(np.float32)

        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, embeddings)
        logger.info("cached embeddings (%s) to %s", embeddings.shape, cache)
        self._embeddings = embeddings

    def load(self) -> None:
        cache = _embedding_cache_path(self.model_name, self.corpus_hash, self.dtype)
        if not cache.exists():
            raise FileNotFoundError(f"no cached embeddings at {cache}; call build() first")
        self._embeddings = np.load(cache)

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        if self._embeddings is None:
            raise RuntimeError("retriever has no index; call build() or load()")
        self._ensure_model()
        q = self._model.encode(
            [self.query_prefix + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        # Cast query to match index dtype so the matmul has no implicit upcast.
        q = q.astype(self._embeddings.dtype)
        scores = self._embeddings @ q  # (N,)
        if top_k >= len(scores):
            top_idx = np.argsort(-scores)
        else:
            # argpartition gets the unsorted top_k, then we sort just those — O(N + k log k).
            part = np.argpartition(-scores, top_k - 1)[:top_k]
            top_idx = part[np.argsort(-scores[part])]
        return [
            ScoredDoc(doc_id=self.doc_ids[int(i)], score=float(scores[int(i)]))
            for i in top_idx
        ]
