"""Entry point for `make bench` — runs all configurations in one go.

Each retriever is benchmarked in its own loop, so cold/warm latency is measured
fresh per config rather than carrying warm-state across configs. We pin
OMP_NUM_THREADS=1 by default so latency reflects single-query single-worker
serve; multi-worker scaling is a deployment concern, not a recall question,
and discussed in DESIGN.md instead.
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
from dataclasses import asdict
from datetime import datetime, timezone

import psutil

from src.bench import benchmark
from src.config import RESULTS_DIR
from src.data_loader import load_fiqa
from src.index.build import build_bm25, build_dense
from src.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


def _hardware_summary() -> dict[str, str | int]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "logical_cores": psutil.cpu_count(logical=True) or -1,
        "physical_cores": psutil.cpu_count(logical=False) or -1,
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
        "python_version": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark retrievers on FiQA dev.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["bm25", "dense", "hybrid_rrf", "hybrid_linear"],
        help="Subset of configs to run.",
    )
    parser.add_argument("--candidate-pool", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.5, help="Linear-fusion weight on BM25.")
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    hw = _hardware_summary()
    logger.info("hardware: %s", hw)

    dataset = load_fiqa()
    bm25 = build_bm25(dataset)
    dense = build_dense(dataset)

    results = []
    for cfg in args.configs:
        if cfg == "bm25":
            ret = bm25
        elif cfg == "dense":
            ret = dense
        elif cfg == "hybrid_rrf":
            ret = HybridRetriever(
                bm25, dense, fusion="rrf", rrf_k=args.rrf_k,
                candidates_per_retriever=args.candidate_pool,
            )
        elif cfg == "hybrid_linear":
            ret = HybridRetriever(
                bm25, dense, fusion="linear", linear_alpha=args.alpha,
                candidates_per_retriever=args.candidate_pool,
            )
        else:
            raise SystemExit(f"unknown config: {cfg}")

        logger.info("==== benchmarking %s ====", ret.name)
        results.append(benchmark(ret, dataset, candidate_pool=args.candidate_pool))

    out = RESULTS_DIR / "bench.json"
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "hardware": hw,
        "dataset": {
            "name": "fiqa",
            "split": "dev",
            "n_corpus": len(dataset.corpus),
            "n_queries": len(dataset.queries),
            "corpus_hash": dataset.corpus_hash,
        },
        "results": [
            {k: v for k, v in asdict(r).items() if k != "per_query_results"}
            for r in results
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    import json as _json

    out.write_text(_json.dumps(payload, indent=2) + "\n")
    logger.info("wrote %s", out)

    # Pretty stdout summary
    print()
    print(f"{'config':<40} {'R@10':>6} {'MRR':>6} {'cold p95':>9} {'warm p95':>9} {'RAM MB':>8}")
    for r in results:
        print(
            f"{r.retriever:<40} {r.recall_at_10:>6.4f} {r.mrr:>6.4f} "
            f"{r.cold_p95_ms:>9.2f} {r.warm_p95_ms:>9.2f} {r.peak_rss_mb:>8.1f}"
        )


if __name__ == "__main__":
    main()
