"""Pick worst-performing queries from the chosen retriever and dump them.

Failure analysis is rendered to results/failures.md by hand from the cases
this script surfaces. We pick three:
  1. Lowest reciprocal rank where gold IS retrieved (ranking failure).
  2. Recall@10 = 0 with non-empty top-5 (the system silently misses).
  3. Worst case in the short-query bucket (smallest n; hard for any system).

Run with:
    python -m src.failure_analysis --retriever hybrid_linear --alpha 0.3
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from src.bench import benchmark
from src.config import RESULTS_DIR
from src.data_loader import load_fiqa
from src.index.build import build_bm25, build_dense
from src.metrics import recall_at_k, reciprocal_rank
from src.retrieval.hybrid import HybridRetriever


def _format_passage(text: str, n_chars: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n_chars else text[: n_chars - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retriever",
        choices=["dense", "hybrid_rrf", "hybrid_linear"],
        default="hybrid_linear",
    )
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    dataset = load_fiqa()
    bm25 = build_bm25(dataset)
    dense = build_dense(dataset)

    if args.retriever == "dense":
        retriever = dense
    elif args.retriever == "hybrid_rrf":
        retriever = HybridRetriever(bm25, dense, fusion="rrf")
    else:
        retriever = HybridRetriever(bm25, dense, fusion="linear", linear_alpha=args.alpha)

    bench = benchmark(retriever, dataset)
    per_query = bench.per_query_results

    # Score each scored query (those with gold) by R@10 and rank-of-first-gold.
    scored: list[dict[str, Any]] = []
    for qid, results in per_query.items():
        gold = set(dataset.qrels.get(qid, {}).keys())
        if not gold:
            continue
        r10 = recall_at_k(results, gold, k=10)
        rr = reciprocal_rank(results, gold)
        # Rank position of *each* gold doc in the result list (1-based; large if absent).
        gold_ranks: dict[str, int] = {}
        for rank, doc in enumerate(results, start=1):
            if doc.doc_id in gold:
                gold_ranks[doc.doc_id] = rank
        for d in gold:
            gold_ranks.setdefault(d, len(results) + 1)

        scored.append(
            {
                "qid": qid,
                "query": dataset.queries[qid],
                "n_tokens": len(dataset.queries[qid].split()),
                "recall_10": r10,
                "rr": rr,
                "best_gold_rank": min(gold_ranks.values()),
                "gold_ranks": gold_ranks,
                "top5": [
                    {
                        "rank": rank,
                        "doc_id": d.doc_id,
                        "score": d.score,
                        "passage": _format_passage(dataset.corpus.get(d.doc_id, "")),
                    }
                    for rank, d in enumerate(results[:5], start=1)
                ],
                "gold_passages": {
                    g: _format_passage(dataset.corpus.get(g, "")) for g in gold
                },
            }
        )

    # Selection rules — pick 3 qualitatively-distinct failure modes:
    #   (a) outright miss: recall=0, multiple gold docs (system is silently
    #       missing a well-supported question)
    #   (b) deep-rank gold: at least one gold IS retrieved but barely (rank 8-10)
    #       so we can study what almost-but-not-quite worked
    #   (c) short-query failure: bucket the system already underperforms in
    misses = [s for s in scored if s["recall_10"] == 0.0]
    deep_rank = [
        s for s in scored if s["best_gold_rank"] >= 5 and s["recall_10"] > 0
    ]
    short_queries = [s for s in scored if s["n_tokens"] < 5]

    selected: list[dict[str, Any]] = []
    if misses:
        selected.append(sorted(misses, key=lambda s: -len(s["gold_passages"]))[0])
    if deep_rank:
        selected.append(sorted(deep_rank, key=lambda s: -s["best_gold_rank"])[0])
    if short_queries:
        selected.append(sorted(short_queries, key=lambda s: s["recall_10"])[0])

    out = RESULTS_DIR / "failure_candidates.json"
    out.write_text(
        json.dumps(
            {
                "retriever": retriever.name,
                "selected": selected,
                "n_misses": len(misses),
                "n_deep_rank": len(deep_rank),
                "n_short": len(short_queries),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out}; selected {len(selected)} candidates")
    for s in selected:
        print(
            f"  qid={s['qid']:>4} R@10={s['recall_10']:.2f} "
            f"best_gold_rank={s['best_gold_rank']:>4} "
            f"tokens={s['n_tokens']:>2} -- {s['query'][:80]}"
        )


if __name__ == "__main__":
    main()
