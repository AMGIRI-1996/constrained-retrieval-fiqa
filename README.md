# Constrained Retrieval — BEIR / FiQA

A CPU-only retrieval system over BEIR FiQA (~57K financial Q&A passages) that
satisfies a production-style constraint envelope:

- **CPU only** — no GPU at index or serve time
- **Latency** — p95 ≤ 50 ms per query, measured after warmup
- **Memory** — index footprint ≤ 2 GB RAM at serve time

## Chosen operating point

**Hybrid linear interpolation, BM25 weight α = 0.3, dense = bge-small-en-v1.5
FP32, top-100 candidates per branch.**

| metric | value | constraint |
|---|---:|---|
| Recall@10 | **0.4897** | — |
| MRR | **0.5101** | — |
| warm p95 latency | **13.55 ms** | ≤ 50 ms ✓ |
| peak RSS | ~759 MB | ≤ 2 GB ✓ |

See [`DESIGN.md`](DESIGN.md) for the full benchmark table (16 rows), cold/warm
latency breakdown, counterintuitive findings, approaches that didn't pan out,
and production concerns. Raw output in [`results/bench.json`](results/bench.json)
and [`results/ablations.json`](results/ablations.json). Three failure cases
analysed in [`results/failures.md`](results/failures.md).

## Quickstart (local)

```bash
make install        # creates .venv, installs pinned deps
make index          # downloads FiQA, builds BM25 + dense indexes (~25 min one-time encode)
make eval           # runs full benchmark, writes results/bench.json (~3 min)
make ablations      # runs all ablations, writes results/ablations.json (~5 min)
make failures       # generates failure-case candidates -> seeds results/failures.md
make test           # unit tests (28 tests; pure functions only, fast)
```

## Quickstart (Docker)

```bash
make docker-bench   # builds image, runs `make eval` inside, results land in results/
```

The Dockerfile pins Python 3.11 + `requirements.txt` for reproducibility.
Quality metrics (Recall@10, MRR, ablation deltas) reproduce inside the
container within the spec's 5% relative tolerance. Latency is reported on
native macOS to avoid the Linux-VM overhead Docker imposes on Apple Silicon.

## CLI

```bash
python -m src.search --query "what is short selling?" --top-k 10                 # default = bm25
python -m src.search --query "what is short selling?" --retriever dense
python -m src.search --query "what is short selling?" --retriever hybrid
```

The CLI loads pre-built indexes from `artifacts/` if present; otherwise it
builds them on first run. To run the chosen operating point (hybrid linear
α=0.3) interactively, see `src/failure_analysis.py` for the wiring.

## Repo layout

```
├── README.md             # this file
├── DESIGN.md             # design doc: chosen config, benchmark table, trade-offs, "didn't pan out"
├── Dockerfile            # reproducible runtime
├── Makefile              # make install | index | eval | bench | ablations | failures | test | docker-bench
├── pyproject.toml        # ruff + pytest config
├── requirements.txt      # pinned deps
├── src/
│   ├── search.py         # CLI entry point
│   ├── run_bench.py      # `make eval` -> results/bench.json (4 baseline configs)
│   ├── ablations.py      # `make ablations` -> results/ablations.json (alpha sweep, FP16, etc.)
│   ├── failure_analysis.py # picks worst dev queries for failures.md
│   ├── bench.py          # benchmark harness: stratified + cold/warm + RAM sampler
│   ├── eval.py           # simple eval (Recall@10, MRR) with pytrec_eval cross-check
│   ├── metrics.py        # pure-python recall_at_k, reciprocal_rank, percentile, mean
│   ├── data_loader.py    # FiQA loader (deterministic ordering + corpus_hash)
│   ├── config.py         # constants & paths
│   ├── index/build.py    # builds BM25 + dense indexes
│   └── retrieval/
│       ├── base.py       # Retriever protocol + ScoredDoc dataclass
│       ├── bm25.py       # BM25 via bm25s with Snowball stemming
│       ├── dense.py      # bge-small-en-v1.5 with corpus-hash-keyed embedding cache
│       ├── fusion.py     # rrf_fuse + linear_fuse (pure functions, unit-tested)
│       ├── hybrid.py     # HybridRetriever: BM25 + dense + fusion
│       └── rerank.py     # CrossEncoderReranker (ablation only; fails latency budget)
├── tests/                # 28 unit tests (rrf_fuse, linear_fuse, stratification, metric edges)
├── results/
│   ├── bench.json        # `make eval` output (4 baselines, hardware metadata)
│   ├── ablations.json    # `make ablations` output (alpha sweep, FP16, MiniLM, cross-encoder, ...)
│   ├── failures.md       # 3 failure cases with diagnoses + concrete fixes
│   └── failure_candidates.json  # raw per-query data for failure analysis
└── data/                 # downloaded FiQA bundle (gitignored)
```

## Reproducibility notes

- All seeds, sort orders, and tiebreaks are deterministic. `corpus_hash`
  (SHA1 over sorted doc_id, passage text) is the cache key for dense
  embeddings, so any corpus mutation invalidates the cache automatically.
- `pytrec_eval` cross-checks every aggregate Recall@10 / MRR; a mismatch
  beyond tolerance raises immediately.
- Hardware in benchmarks: **Apple M4 Max, 16 cores (12P + 4E), 64 GB RAM**.
  `OMP_NUM_THREADS=1` for serve-latency measurement (single-worker).
  See DESIGN.md §1, §3 for the full hardware/methodology discussion.

## What I'd do with another day

See DESIGN.md Appendix B — the highest-value next step is fine-tuning a
cross-encoder on FiQA-domain pairs (the off-domain `ms-marco-MiniLM-L-6-v2`
hurt quality in our ablation), and an LLM-judge re-labelling pass to estimate
how much of the FiQA reported-recall ceiling is annotation sparsity.
