"""Embedding model (Task 4): HuggingFace sentence-transformers, runs locally, no API key."""
from __future__ import annotations

from langchain_core.embeddings import Embeddings

from app import config


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded."""


def get_embeddings() -> Embeddings:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:  # missing package, no internet on first download, bad model name
        raise EmbeddingError(f"Could not load embedding model '{config.EMBEDDING_MODEL}': {exc}") from exc
