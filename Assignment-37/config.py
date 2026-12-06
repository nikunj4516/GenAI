"""Central configuration. Secrets and tunables come from environment variables / .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {os.getenv(name)!r}") from None


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be a number, got {os.getenv(name)!r}") from None


# --------------------------------------------------------------------------- #
# AstraDB (DataStax)
# --------------------------------------------------------------------------- #
ASTRA_TOKEN: str = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "").strip()
ASTRA_ENDPOINT: str = os.getenv("ASTRA_DB_API_ENDPOINT", "").strip().rstrip("/")
ASTRA_KEYSPACE: str | None = os.getenv("ASTRA_DB_KEYSPACE", "").strip() or None  # None = the DB's default keyspace
# The vector dimension is fixed when a collection is created, so use a NEW collection name
# whenever you switch to an embedding model with a different dimension.
ASTRA_COLLECTION: str = os.getenv("ASTRA_COLLECTION", "pdf_query_rag").strip()

# --------------------------------------------------------------------------- #
# LLM (Groq through LangChain)
# --------------------------------------------------------------------------- #
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
# llama-3.3-70b-versatile / llama-3.1-8b-instant were retired on 16 Aug 2026.
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_REASONING_EFFORT: str = os.getenv("GROQ_REASONING_EFFORT", "low").strip().lower()
LLM_TEMPERATURE: float = _float("LLM_TEMPERATURE", 0.1)
LLM_MAX_TOKENS: int = _int("LLM_MAX_TOKENS", 1024)  # reasoning models spend part of this on thinking
LLM_TIMEOUT_SECONDS: float = _float("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES: int = _int("LLM_MAX_RETRIES", 2)

# --------------------------------------------------------------------------- #
# PDF, chunking, embeddings, retrieval
# --------------------------------------------------------------------------- #
PDF_PATH: Path = Path(os.getenv("PDF_PATH", str(PROJECT_ROOT / "data" / "sample_document.pdf"))).expanduser()
MAX_UPLOAD_MB: int = _int("MAX_UPLOAD_MB", 25)
CHUNK_SIZE: int = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 150)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # 384 dimensions
TOP_K: int = _int("TOP_K", 4)

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
LOG_DIR: Path = PROJECT_ROOT / "logs"
