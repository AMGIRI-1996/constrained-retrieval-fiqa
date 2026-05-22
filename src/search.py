"""CLI entry point.

`python -m src.search --query "..." --top-k 10 --retriever {bm25|dense|hybrid}`

Retrievers are instantiated lazily from artifacts on disk if available, falling
back to in-memory build. We don't try to be clever about caching across CLI
invocations — that's what `make bench` is for.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

from src.config import ARTIFACTS_DIR, DEFAULT_TOP_K
from src.data_loader import load_fiqa
from src.index.build import build_bm25
from src.retrieval.base import Retriever
from src.retrieval.bm25 import BM25Retriever


def _load_or_build_bm25(stem: bool = True) -> Retriever:
    name = "bm25" if stem else "bm25_no_stem"
    artifact_dir = ARTIFACTS_DIR / name
    dataset = load_fiqa()
    if artifact_dir.exists():
        retriever = BM25Retriever(doc_ids=dataset.doc_ids, stem=stem)
        retriever.load(artifact_dir)
        return retriever
    return build_bm25(dataset, stem=stem)


@click.command()
@click.option("--query", required=True, help="Natural-language query string.")
@click.option("--top-k", default=DEFAULT_TOP_K, show_default=True, type=int)
@click.option(
    "--retriever",
    type=click.Choice(["bm25", "dense", "hybrid"]),
    default="bm25",
    show_default=True,
)
def main(query: str, top_k: int, retriever: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if retriever == "bm25":
        ret = _load_or_build_bm25()
    else:
        click.echo(f"retriever={retriever} not yet wired into CLI", err=True)
        sys.exit(2)

    results = ret.search(query, top_k)
    dataset = load_fiqa()
    for rank, hit in enumerate(results, start=1):
        passage = dataset.corpus.get(hit.doc_id, "")[:200]
        click.echo(f"{rank:>3}. score={hit.score:>8.4f}  {hit.doc_id}  {passage}")


if __name__ == "__main__":
    main()
