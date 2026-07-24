"""
embeddings.py — Shared HuggingFace embedding model for Lyons Park BNB Agent.

BAAI/bge-small-en-v1.5 is loaded ONCE at module import time and stored in
_EMBED_MODEL.  Every call to get_embed_model() returns the same object so
the PyTorch weights are only allocated once per process, regardless of how
many times the function is called.

For the API (main.py): Uvicorn forks workers AFTER importing this module,
so each worker gets its own copy of the weights — unavoidable with a forking
server, but bge-small-en-v1.5 is only ~130 MB so two workers cost ~260 MB
total, well within the 2 G container limit.

For the indexer (indexer.py): runs as a single process, one copy, no issue.
"""

from __future__ import annotations

import logging

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

logger = logging.getLogger(__name__)

# ── Single shared instance ──────────────────────────────────────────────────────
# Loaded once when this module is first imported.  Do NOT call
# HuggingFaceEmbedding() anywhere else in the codebase.
_EMBED_MODEL: HuggingFaceEmbedding | None = None


def get_embed_model() -> HuggingFaceEmbedding:
    """Return the shared embedding model, initialising it on first call."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        logger.info("Loading BAAI/bge-small-en-v1.5 embedding model (CPU)…")
        _EMBED_MODEL = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5",
            device="cpu",
            embed_batch_size=8,
        )
        logger.info("Embedding model ready.")
    return _EMBED_MODEL