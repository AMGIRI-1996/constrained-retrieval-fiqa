"""Index builders.

Each retriever owns its build logic; this module is a thin wrapper that the
Makefile calls so that `make index` materialises every persistent artifact
needed by `make eval` / `make bench`.
"""

from __future__ import annotations

import logging

from src.config import ARTIFACTS_DIR
from src.data_loader import FiqaDataset
from src.retrieval.bm25 import BM25Retriever

logger = logging.getLogger(__name__)


def build_bm25(dataset: FiqaDataset, *, stem: bool = True) -> BM25Retriever:
    """Build the BM25 index in memory and persist it to artifacts/."""
    retriever = BM25Retriever(doc_ids=dataset.doc_ids, stem=stem)
    corpus_texts = [dataset.corpus[d] for d in dataset.doc_ids]
    retriever.build(corpus_texts)
    dest = ARTIFACTS_DIR / retriever.name
    retriever.save(dest)
    logger.info("BM25(%s) saved to %s", retriever.name, dest)
    return retriever
