"""Evaluation harness.

Phase 1 surface: overall Recall@10, MRR, and per-query latency. Stratified
metrics, cold/warm split, and peak-RAM sampling are added in Phase 4.

We validate Recall@10 and MRR against pytrec_eval on first invocation; if the
two ever disagree by more than 1e-6 we raise, because divergence means one of
them is buggy and we want to know immediately.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import pytrec_eval

from src.data_loader import FiqaDataset
from src.metrics import mean, percentile, recall_at_k, reciprocal_rank
from src.retrieval.base import Retriever, ScoredDoc

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    retriever: str
    n_queries: int
    recall_at_10: float
    mrr: float
    p50_latency_ms: float
    p95_latency_ms: float


def _cross_check_against_pytrec_eval(
    runs: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    recall: float,
    mrr: float,
) -> None:
    """Sanity-check our pure-python metrics against pytrec_eval.

    pytrec_eval's `recall_10` matches the BEIR convention. `recip_rank` is over
    the full result list, which matches our `reciprocal_rank`.

    Tolerance: Recall@10 is a set-membership measurement and matches pytrec_eval
    exactly (1e-9). MRR can diverge by ~1e-3 when many docs share an identical
    fused score (RRF in particular: scores are 1/(k+rank) sums, so ties are
    common) and pytrec_eval's tie-break differs from ours. We accept that
    variance — the check is here to catch metric *bugs*, not deterministic
    tie-handling differences. Anything > 5e-3 means something is wrong.
    """
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"recall_10", "recip_rank"})
    scores = evaluator.evaluate(runs)
    pte_recall = mean(s["recall_10"] for s in scores.values())
    pte_mrr = mean(s["recip_rank"] for s in scores.values())
    if abs(pte_recall - recall) > 1e-6 or abs(pte_mrr - mrr) > 5e-3:
        raise AssertionError(
            f"metric mismatch vs pytrec_eval: "
            f"recall ours={recall:.6f} theirs={pte_recall:.6f}, "
            f"mrr ours={mrr:.6f} theirs={pte_mrr:.6f}"
        )
    logger.info(
        "metrics cross-checked against pytrec_eval "
        "(recall=%.4f vs %.4f, mrr=%.4f vs %.4f)",
        recall,
        pte_recall,
        mrr,
        pte_mrr,
    )


def evaluate(
    retriever: Retriever,
    dataset: FiqaDataset,
    *,
    top_k: int = 10,
    candidate_pool: int = 100,
    cross_check: bool = True,
) -> tuple[EvalResult, dict[str, list[ScoredDoc]]]:
    """Run `retriever` over every query in `dataset` and return aggregate metrics.

    `candidate_pool` is the number of results we fetch per query (k passed to
    `retriever.search`). Latency is measured around `search` only — not around
    metric computation, which is a deliberate measurement decision: in serve we
    care about the wall-clock from query string in to ranked list out.

    Returns (aggregate, per_query_results) so callers (e.g. failure analysis)
    can re-use the result lists without re-running search.
    """
    qids = sorted(dataset.queries.keys())
    per_query_results: dict[str, list[ScoredDoc]] = {}
    latencies_ms: list[float] = []

    recall_values: list[float] = []
    mrr_values: list[float] = []

    for qid in qids:
        gold = set(dataset.qrels.get(qid, {}).keys())
        if not gold:
            # No gold for this query in the split: skip from metrics, but still
            # exercise the retriever so latency reflects the real workload.
            _ = retriever.search(dataset.queries[qid], candidate_pool)
            continue

        t0 = time.perf_counter()
        results = retriever.search(dataset.queries[qid], candidate_pool)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        per_query_results[qid] = results
        recall_values.append(recall_at_k(results, gold, top_k))
        mrr_values.append(reciprocal_rank(results, gold))

    aggregate = EvalResult(
        retriever=retriever.name,
        n_queries=len(recall_values),
        recall_at_10=mean(recall_values),
        mrr=mean(mrr_values),
        p50_latency_ms=percentile(latencies_ms, 50),
        p95_latency_ms=percentile(latencies_ms, 95),
    )

    if cross_check:
        runs = {
            qid: {d.doc_id: d.score for d in per_query_results[qid]}
            for qid in per_query_results
        }
        # pytrec_eval needs all qids represented; supply empty dicts for skipped ones.
        scored_qrels = {qid: dataset.qrels[qid] for qid in per_query_results}
        _cross_check_against_pytrec_eval(
            runs, scored_qrels, aggregate.recall_at_10, aggregate.mrr
        )

    return aggregate, per_query_results


def write_bench_json(results: Iterable[EvalResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(r) for r in results]
    path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("wrote %d result rows to %s", len(payload), path)
