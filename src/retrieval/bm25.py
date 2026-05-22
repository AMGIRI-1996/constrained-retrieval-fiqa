"""BM25 retriever backed by `bm25s`.

We use bm25s rather than rank_bm25 because its scipy-sparse vectorised scoring
is roughly an order of magnitude faster on a corpus this size, and because it
exposes a stable on-disk format we can cache.

Tokenisation: lower-cased, English stop-words removed, Snowball-stemmed. We
expose `stem` as a constructor argument so the no-stem ablation in DESIGN.md
can flip a single flag.
"""

from __future__ import annotations

import logging
from pathlib import Path

import bm25s
import Stemmer

from src.retrieval.base import ScoredDoc

logger = logging.getLogger(__name__)


def _build_stemmer(stem: bool) -> Stemmer.Stemmer | None:
    return Stemmer.Stemmer("english") if stem else None


class BM25Retriever:
    """BM25 over the FiQA corpus."""

    def __init__(self, doc_ids: list[str], stem: bool = True) -> None:
        self.name = "bm25" if stem else "bm25_no_stem"
        self.doc_ids = doc_ids
        self.stem = stem
        self._stemmer = _build_stemmer(stem)
        self._bm25: bm25s.BM25 | None = None

    def build(self, corpus_texts: list[str]) -> None:
        """Tokenise the corpus and build the BM25 index in-memory."""
        if len(corpus_texts) != len(self.doc_ids):
            raise ValueError(
                f"corpus_texts ({len(corpus_texts)}) must align with doc_ids "
                f"({len(self.doc_ids)})"
            )
        logger.info("BM25(%s): tokenising %d docs", self.name, len(corpus_texts))
        tokens = bm25s.tokenize(
            corpus_texts, stopwords="en", stemmer=self._stemmer, show_progress=False
        )
        bm25 = bm25s.BM25()
        bm25.index(tokens, show_progress=False)
        self._bm25 = bm25
        logger.info("BM25(%s): index built", self.name)

    def save(self, dest_dir: Path) -> None:
        if self._bm25 is None:
            raise RuntimeError("call build() before save()")
        dest_dir.mkdir(parents=True, exist_ok=True)
        self._bm25.save(str(dest_dir))

    def load(self, src_dir: Path) -> None:
        self._bm25 = bm25s.BM25.load(str(src_dir))

    def search(self, query: str, top_k: int) -> list[ScoredDoc]:
        if self._bm25 is None:
            raise RuntimeError("retriever has no index; call build() or load()")
        query_tokens = bm25s.tokenize(
            [query], stopwords="en", stemmer=self._stemmer, show_progress=False
        )
        # bm25s returns (idx_matrix, score_matrix), one row per query.
        idx_mat, score_mat = self._bm25.retrieve(query_tokens, k=top_k, show_progress=False)
        idxs = idx_mat[0]
        scores = score_mat[0]
        return [ScoredDoc(doc_id=self.doc_ids[int(i)], score=float(s)) for i, s in zip(idxs, scores)]
