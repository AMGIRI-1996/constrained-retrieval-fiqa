# Reproducible runtime for the FiQA retrieval system.
#
# We pin Python 3.11 + slim base for a small image, install pinned deps in a
# separate layer for build-cache efficiency, and run as non-root. The
# `make eval` entry point downloads the FiQA bundle on first run and writes
# results/ inside the container. Mount results/ from the host to surface the
# bench.json output.

FROM python:3.11-slim

WORKDIR /app

# System deps: only what bm25s, sentence-transformers, and pytrec_eval need.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first so this layer caches across source changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Source code.
COPY src/ ./src/
COPY tests/ ./tests/
COPY pyproject.toml Makefile README.md DESIGN.md ./

# Hugging Face caches under /root by default; create a writable cache dir
# and pin its location so the non-root user can find it.
RUN mkdir -p /app/.hf-cache /app/data /app/artifacts /app/results \
    && useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser
ENV HF_HOME=/app/.hf-cache \
    TRANSFORMERS_OFFLINE=0 \
    OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHON=python

CMD ["make", "eval"]
