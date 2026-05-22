"""Full benchmark harness — what `make bench` runs.

Adds three things on top of the `evaluate()` in src/eval.py:

  1. Stratified Recall@10 buckets (by query length and gold-doc length).
  2. Cold-start (first 20 queries of a fresh process) vs warm (after a
     100-query warmup) p50/p95 split. We measure both in the same process so
     model-load / BLAS-thread-pool warmup costs are attributed only to the
     cold window, which mirrors what a serve process actually experiences.
  3. Peak RSS sampled in a background thread every 50 ms during the run.

Output is written to `results/bench.json` as a list of dicts so the file is
both human-readable and easy to diff between configs.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil

from src.data_loader import FiqaDataset
from src.metrics import mean, percentile, recall_at_k, reciprocal_rank
from src.retrieval.base import Retriever, ScoredDoc

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Stratification helpers
# --------------------------------------------------------------------------


def query_length_bucket(query: str) -> str:
    """Bucket a query by whitespace-token count: short / medium / long.

    Boundaries are inclusive on the lower end (BEIR convention):
        short  : < 5 tokens
        medium : 5..15 tokens
        long   : > 15 tokens
    """
    n = len(query.split())
    if n < 5:
        return "short"
    if n <= 15:
        return "medium"
    return "long"


def long_doc_threshold(corpus: dict[str, str]) -> int:
    """Whitespace-token length at the 90th percentile of the corpus.

    Used to split queries into "gold passage is in the top 10% longest docs"
    vs "rest" — directly answers the spec's stratified-by-doc-length ask.
    """
    lengths = sorted(len(t.split()) for t in corpus.values())
    idx = max(0, int(len(lengths) * 0.9) - 1)
    return lengths[idx]


def gold_in_long_docs(
    qid: str,
    qrels: dict[str, dict[str, int]],
    corpus: dict[str, str],
    threshold: int,
) -> bool:
    """True if any of the query's gold passages exceeds the long-doc threshold."""
    gold_ids = qrels.get(qid, {}).keys()
    return any(len(corpus.get(d, "").split()) >= threshold for d in gold_ids)


# --------------------------------------------------------------------------
# RAM sampler
# --------------------------------------------------------------------------


class _RssSampler:
    """Sample peak RSS in a background thread.

    We sample rather than read at the end because RSS can drop after large
    allocations are freed, which would understate the high-water mark for
    e.g. the embedding cache load.
    """

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self._proc = psutil.Process()
        self._peak_bytes = self._proc.memory_info().rss
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _RssSampler:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._peak_bytes = max(self._peak_bytes, self._proc.memory_info().rss)
            self._stop.wait(self.interval_s)

    @property
    def peak_mb(self) -> float:
        # Snap one final reading on access in case the thread missed the spike.
        self._peak_bytes = max(self._peak_bytes, self._proc.memory_info().rss)
        return self._peak_bytes / (1024 * 1024)


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------


@dataclass
class BenchResult:
    retriever: str
    n_queries_scored: int

    recall_at_10: float
    mrr: float

    # Cold = first WARMUP_COLD queries; warm = post WARMUP_WARM warmup queries.
    cold_p50_ms: float
    cold_p95_ms: float
    warm_p50_ms: float
    warm_p95_ms: float
    overall_p50_ms: float
    overall_p95_ms: float

    peak_rss_mb: float

    # Stratified Recall@10
    recall_short: float
    recall_medium: float
    recall_long: float
    n_short: int
    n_medium: int
    n_long: int

    recall_gold_in_long_docs: float
    recall_gold_in_short_docs: float
    n_gold_in_long: int
    n_gold_in_short: int

    # Bookkeeping
    cold_window: int = 20
    warm_window: int = 100

    # Per-query results retained in memory only; not serialised here.
    per_query_results: dict[str, list[ScoredDoc]] = field(default_factory=dict, repr=False)


WARMUP_COLD = 20
WARMUP_WARM = 100


def benchmark(
    retriever: Retriever,
    dataset: FiqaDataset,
    *,
    top_k: int = 10,
    candidate_pool: int = 100,
) -> BenchResult:
    """Run the full graded benchmark for one retriever."""
    qids = sorted(dataset.queries.keys())
    long_threshold = long_doc_threshold(dataset.corpus)
    logger.info("long-doc threshold (90th %%ile token count): %d", long_threshold)

    per_query: dict[str, list[ScoredDoc]] = {}
    latencies_ms: list[float] = []

    bucket_recalls: dict[str, list[float]] = {"short": [], "medium": [], "long": []}
    long_doc_recalls: list[float] = []
    short_doc_recalls: list[float] = []
    recall_values: list[float] = []
    mrr_values: list[float] = []

    with _RssSampler() as rss:
        # Warmup: hits the model, BLAS thread pool, allocators, branch predictors.
        # We *also* count these toward latency stats because the spec asks for
        # cold-start metrics, but tag them as cold/warm via index.
        for i, qid in enumerate(qids):
            gold = set(dataset.qrels.get(qid, {}).keys())
            query = dataset.queries[qid]
            t0 = time.perf_counter()
            results = retriever.search(query, candidate_pool)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if not gold:
                continue
            per_query[qid] = results
            r = recall_at_k(results, gold, top_k)
            mrr_v = reciprocal_rank(results, gold)
            recall_values.append(r)
            mrr_values.append(mrr_v)
            bucket_recalls[query_length_bucket(query)].append(r)
            if gold_in_long_docs(qid, dataset.qrels, dataset.corpus, long_threshold):
                long_doc_recalls.append(r)
            else:
                short_doc_recalls.append(r)
            del i  # keep linter happy
        peak_mb = rss.peak_mb

    cold = latencies_ms[:WARMUP_COLD]
    warm = latencies_ms[WARMUP_WARM:]
    return BenchResult(
        retriever=retriever.name,
        n_queries_scored=len(recall_values),
        recall_at_10=mean(recall_values),
        mrr=mean(mrr_values),
        cold_p50_ms=percentile(cold, 50),
        cold_p95_ms=percentile(cold, 95),
        warm_p50_ms=percentile(warm, 50),
        warm_p95_ms=percentile(warm, 95),
        overall_p50_ms=percentile(latencies_ms, 50),
        overall_p95_ms=percentile(latencies_ms, 95),
        peak_rss_mb=peak_mb,
        recall_short=mean(bucket_recalls["short"]),
        recall_medium=mean(bucket_recalls["medium"]),
        recall_long=mean(bucket_recalls["long"]),
        n_short=len(bucket_recalls["short"]),
        n_medium=len(bucket_recalls["medium"]),
        n_long=len(bucket_recalls["long"]),
        recall_gold_in_long_docs=mean(long_doc_recalls),
        recall_gold_in_short_docs=mean(short_doc_recalls),
        n_gold_in_long=len(long_doc_recalls),
        n_gold_in_short=len(short_doc_recalls),
        per_query_results=per_query,
    )


def write_bench_json(results: Iterable[BenchResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for r in results:
        d = asdict(r)
        d.pop("per_query_results", None)  # not JSON-friendly and not needed
        payload.append(d)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("wrote %d bench rows to %s", len(payload), path)
