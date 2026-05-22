"""FiQA dataset loader.

Downloads the BEIR FiQA bundle on first use (~25 MB), then loads corpus,
queries, and qrels into deterministic, sorted structures so that downstream
indexing and evaluation are reproducible across runs and machines.
"""

from __future__ import annotations

import hashlib
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

from src.config import BEIR_URL, DATA_DIR, DATASET_NAME, DATASET_SPLIT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FiqaDataset:
    """Loaded FiQA split.

    Attributes:
        corpus: Mapping doc_id -> "title. text" passage. Iteration is sorted by doc_id.
        queries: Mapping query_id -> query text. Iteration is sorted by query_id.
        qrels: Mapping query_id -> {doc_id -> relevance}. Only entries with relevance > 0
            are retained, since BEIR FiQA uses binary relevance.
        doc_ids: Sorted list of corpus doc_ids; the canonical ordering used for any
            arrays that index into the corpus (e.g. dense embedding matrices).
        corpus_hash: Stable SHA1 over (sorted doc_id, passage text) pairs. Used to
            invalidate cached embeddings if the corpus content changes.
    """

    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    doc_ids: list[str]
    corpus_hash: str


def _ensure_dataset_downloaded(dest_dir: Path) -> Path:
    extracted = dest_dir / DATASET_NAME
    if extracted.exists() and (extracted / "corpus.jsonl").exists():
        return extracted

    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / f"{DATASET_NAME}.zip"
    if not archive.exists():
        logger.info("Downloading %s from %s", DATASET_NAME, BEIR_URL)
        urlretrieve(BEIR_URL, archive)  # noqa: S310 - URL is a constant from config

    logger.info("Extracting %s", archive.name)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest_dir)
    return extracted


def _compute_corpus_hash(doc_ids: list[str], corpus: dict[str, str]) -> str:
    h = hashlib.sha1()
    for doc_id in doc_ids:
        h.update(doc_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(corpus[doc_id].encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def load_fiqa(data_dir: Path | None = None, split: str = DATASET_SPLIT) -> FiqaDataset:
    """Load FiQA into a `FiqaDataset` with deterministic ordering."""
    from beir.datasets.data_loader import GenericDataLoader

    base = data_dir or DATA_DIR
    extracted = _ensure_dataset_downloaded(base)

    raw_corpus, raw_queries, raw_qrels = GenericDataLoader(data_folder=str(extracted)).load(
        split=split
    )

    # BEIR returns {"title": ..., "text": ...}; concat into a single passage string.
    corpus = {
        doc_id: f"{(d.get('title') or '').strip()}. {(d.get('text') or '').strip()}".strip(". ")
        for doc_id, d in raw_corpus.items()
    }
    queries = dict(raw_queries)
    qrels = {q: {d: r for d, r in dr.items() if r > 0} for q, dr in raw_qrels.items()}

    doc_ids = sorted(corpus.keys())
    corpus_hash = _compute_corpus_hash(doc_ids, corpus)

    logger.info(
        "FiQA loaded: %d docs, %d queries, %d qrel rows, corpus_hash=%s",
        len(corpus),
        len(queries),
        sum(len(v) for v in qrels.values()),
        corpus_hash[:8],
    )

    return FiqaDataset(
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        doc_ids=doc_ids,
        corpus_hash=corpus_hash,
    )
