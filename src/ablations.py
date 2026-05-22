"""Ablation harness — runs every non-baseline configuration in DESIGN.md.

Designed as a single entry point so a reviewer can `python -m src.ablations`
and reproduce all benchmark-table rows beyond the four baselines. Each
ablation reuses the same `benchmark()` from src/bench.py, so the metrics are
directly comparable to results/bench.json.

We split this from run_bench so that the baselines stay fast to re-run while
the heavy ablations (BM25 no-stem rebuild, MiniLM encode, etc.) are opt-in.
"""

from __future__ import annotations

import argparse
import json
import logging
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


def _hardware() -> dict[str, str | int]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False) or -1,
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
    }


def alpha_sweep(dataset, bm25, dense, alphas: list[float]) -> list[dict]:
    """Sweep linear-fusion weight to find whether any beats dense-alone."""
    out = []
    for a in alphas:
        ret = HybridRetriever(bm25, dense, fusion="linear", linear_alpha=a)
        logger.info("==== alpha sweep: alpha=%g (%s) ====", a, ret.name)
        r = benchmark(ret, dataset)
        d = {k: v for k, v in asdict(r).items() if k != "per_query_results"}
        d["ablation"] = "alpha_sweep"
        d["alpha"] = a
        out.append(d)
    return out


def candidate_pool_sweep(dataset, bm25, dense, pools: list[int]) -> list[dict]:
    """Vary the per-branch candidate pool fed into RRF."""
    out = []
    for c in pools:
        ret = HybridRetriever(bm25, dense, fusion="rrf", candidates_per_retriever=c)
        logger.info("==== candidate pool sweep: c=%d (%s) ====", c, ret.name)
        r = benchmark(ret, dataset, candidate_pool=c)
        d = {k: v for k, v in asdict(r).items() if k != "per_query_results"}
        d["ablation"] = "candidate_pool"
        d["candidate_pool"] = c
        out.append(d)
    return out


def bm25_tokenisation(dataset) -> list[dict]:
    """BM25 stemmed vs no-stem on a financial corpus (tickers/acronyms)."""
    out = []
    for stem in (True, False):
        ret = build_bm25(dataset, stem=stem)
        logger.info("==== BM25 tokenisation: stem=%s (%s) ====", stem, ret.name)
        r = benchmark(ret, dataset)
        d = {k: v for k, v in asdict(r).items() if k != "per_query_results"}
        d["ablation"] = "bm25_tokenisation"
        d["stem"] = stem
        out.append(d)
    return out


def dense_dtype(dataset) -> list[dict]:
    """Dense bge-small at FP32 vs FP16 (memory ablation)."""
    out = []
    for dtype in ("fp32", "fp16"):
        ret = build_dense(dataset, dtype=dtype)
        logger.info("==== dense dtype: dtype=%s (%s) ====", dtype, ret.name)
        r = benchmark(ret, dataset)
        d = {k: v for k, v in asdict(r).items() if k != "per_query_results"}
        d["ablation"] = "dense_dtype"
        d["dtype"] = dtype
        out.append(d)
    return out


def dense_model_choice(dataset, models: list[str]) -> list[dict]:
    """Compare dense models at the same dtype.

    Includes bge-base if requested -- almost certainly fails the latency
    budget but the spec wants the rejection reported with numbers.
    """
    out = []
    for model_name in models:
        ret = build_dense(dataset, model_name=model_name, dtype="fp32")
        logger.info("==== dense model: %s (%s) ====", model_name, ret.name)
        r = benchmark(ret, dataset)
        d = {k: v for k, v in asdict(r).items() if k != "per_query_results"}
        d["ablation"] = "dense_model"
        d["model_name"] = model_name
        out.append(d)
    return out


ABLATIONS = {
    "alpha_sweep": lambda ds, b, d: alpha_sweep(ds, b, d, [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]),
    "candidate_pool": lambda ds, b, d: candidate_pool_sweep(ds, b, d, [10, 50, 100, 200]),
    "bm25_tokenisation": lambda ds, b, d: bm25_tokenisation(ds),
    "dense_dtype": lambda ds, b, d: dense_dtype(ds),
    "dense_model_minilm": lambda ds, b, d: dense_model_choice(
        ds, ["sentence-transformers/all-MiniLM-L6-v2"]
    ),
    "dense_model_bge_base": lambda ds, b, d: dense_model_choice(ds, ["BAAI/bge-base-en-v1.5"]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation experiments on FiQA dev.")
    parser.add_argument(
        "--ablations",
        nargs="+",
        default=list(ABLATIONS.keys()),
        choices=list(ABLATIONS.keys()),
    )
    parser.add_argument("--out", default="results/ablations.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    dataset = load_fiqa()
    bm25 = build_bm25(dataset)
    dense = build_dense(dataset)

    all_rows: list[dict] = []
    for ablation_name in args.ablations:
        all_rows.extend(ABLATIONS[ablation_name](dataset, bm25, dense))

    out = RESULTS_DIR / "ablations.json"
    # Merge with any existing rows so successive `--ablations <subset>` runs
    # accumulate into one file. Rows are keyed by (ablation, retriever) and
    # the most recent run wins on conflict.
    existing_rows: list[dict] = []
    if out.exists():
        try:
            existing_rows = json.loads(out.read_text()).get("rows", [])
        except json.JSONDecodeError:
            logger.warning("existing %s is malformed; overwriting", out)

    new_keys = {(r.get("ablation"), r.get("retriever")) for r in all_rows}
    merged = [
        r for r in existing_rows if (r.get("ablation"), r.get("retriever")) not in new_keys
    ] + all_rows

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "hardware": _hardware(),
        "rows": merged,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(
        "wrote %s (%d total rows, %d new this run)", out, len(merged), len(all_rows)
    )


if __name__ == "__main__":
    main()
