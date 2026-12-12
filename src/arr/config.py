"""Shared paths and constants. Owner: Madi Mussabekov (integration)."""
from __future__ import annotations

import os
from pathlib import Path

# Project root = two levels above this file (src/arr/config.py -> project).
ROOT = Path(os.environ.get("ARR_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CACHE = DATA / "cache"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

for _p in (PROCESSED, CACHE, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# The three retrieval actions of the contextual bandit, in fixed order.
ACTIONS = ("bm25", "dense", "hybrid")

# Datasets used in the project. "pydocs" is our domain corpus.
DATASETS = ("scifact", "fiqa", "pydocs")

# Local models served by Ollama.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("ARR_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.environ.get("ARR_LLM_MODEL", "llama3.1:8b")

# Retrieval depth used for metrics and for rank fusion.
TOP_K = 10
FUSION_DEPTH = 100

# Default price of time: reward = nDCG@10 - LAMBDA * latency / 100 ms.
DEFAULT_LAMBDA = 0.05
LAMBDA_GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)

SEED = 42
