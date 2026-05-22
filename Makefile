.PHONY: help install index eval bench ablations failures test lint clean docker docker-bench

PYTHON ?= .venv/bin/python
OMP_NUM_THREADS ?= 1
CHOSEN_ALPHA ?= 0.3

help:
	@echo "Common targets:"
	@echo "  install        Create venv and install pinned deps"
	@echo "  index          Download FiQA + build BM25 and dense indexes"
	@echo "  eval           Run full benchmark (4 baselines) -> results/bench.json"
	@echo "  bench          Alias for eval"
	@echo "  ablations      Run all ablations -> results/ablations.json"
	@echo "  failures       Run failure analysis on chosen config -> results/failures.md inputs"
	@echo "  test           Run pytest"
	@echo "  lint           Run ruff"
	@echo "  docker         Build the Docker image"
	@echo "  docker-bench   Build image and run end-to-end bench in container"

install:
	python3.11 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

index:
	OMP_NUM_THREADS=$(OMP_NUM_THREADS) $(PYTHON) -c "from src.data_loader import load_fiqa; from src.index.build import build_bm25, build_dense; ds = load_fiqa(); build_bm25(ds); build_dense(ds)"

eval bench:
	OMP_NUM_THREADS=$(OMP_NUM_THREADS) $(PYTHON) -m src.run_bench

ablations:
	OMP_NUM_THREADS=$(OMP_NUM_THREADS) $(PYTHON) -m src.ablations

failures:
	OMP_NUM_THREADS=$(OMP_NUM_THREADS) $(PYTHON) -m src.failure_analysis --retriever hybrid_linear --alpha $(CHOSEN_ALPHA)

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src/ tests/

docker:
	docker build -t constrained-retrieval-fiqa:latest .

docker-bench: docker
	docker run --rm -v $(PWD)/results:/app/results constrained-retrieval-fiqa:latest make eval

clean:
	rm -rf .venv artifacts/* data/* results/bench.json results/ablations.json results/failure_candidates.json
