# Constrained Retrieval — BEIR / FiQA

A CPU-only retrieval system over BEIR FiQA (~57K financial Q&A passages) that
satisfies a production-style constraint envelope:

- **CPU only** — no GPU at index or serve time
- **Latency** — p95 ≤ 50 ms per query, measured after warmup
- **Memory** — index footprint ≤ 2 GB RAM at serve time

Implements three retrievers (BM25, dense, hybrid) and a benchmark harness that
reports overall, stratified, and cold/warm latency metrics. See
[`DESIGN.md`](DESIGN.md) for the chosen operating point, full benchmark table,
and discussion.

## Quickstart (Docker)

```bash
make docker-bench   # build image + run end-to-end eval
```

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make index          # download FiQA, build BM25 + dense indexes
make eval           # run full benchmark, write results/bench.json
```

## CLI

```bash
python -m src.search --query "what is short selling?" --top-k 10
python -m src.search --query "what is short selling?" --top-k 10 --retriever bm25
python -m src.search --query "what is short selling?" --top-k 10 --retriever dense
python -m src.search --query "what is short selling?" --top-k 10 --retriever hybrid
```

## Repo layout

```
├── README.md             # this file
├── DESIGN.md             # design doc: chosen config, benchmark table, trade-offs
├── Dockerfile            # reproducible runtime
├── Makefile              # make index | eval | bench | test | docker-bench
├── pyproject.toml        # ruff + pytest config
├── requirements.txt      # pinned deps
├── src/
│   ├── search.py         # CLI entry point
│   ├── config.py         # constants & paths
│   ├── data_loader.py    # FiQA loader (deterministic ordering, corpus hash)
│   ├── eval.py           # evaluation harness (Recall@10, MRR, latency, RAM)
│   ├── index/            # indexing code (BM25, dense embedding cache)
│   └── retrieval/        # retrievers (BM25, dense, hybrid + fusion)
├── tests/                # unit tests (rrf_fuse, stratify_by_length, ...)
├── results/
│   ├── bench.json        # reproducible benchmark output
│   └── failures.md       # 3 failure cases with diagnoses
└── data/                 # downloaded FiQA bundle (gitignored)
```

## Hardware reported in DESIGN.md

Latency numbers in `DESIGN.md` are measured natively on Apple M4 Max
(16-core, 64 GB). Quality metrics (Recall@10, MRR) are hardware-independent
and reproduce inside the Docker image within 5% relative tolerance.
