"""Project-wide constants and paths.

Centralised so that ablations and the CLI agree on artifact locations and the
deterministic seed used for any sampling/shuffling.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"

# Dataset
DATASET_NAME = "fiqa"
DATASET_SPLIT = "dev"
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"

# Retrieval defaults
DEFAULT_TOP_K = 10
DEFAULT_CANDIDATES_PER_RETRIEVER = 100  # for hybrid fusion
DEFAULT_RRF_K = 60

# Reproducibility
SEED = 42

# Models
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DENSE_BATCH_SIZE = 64
