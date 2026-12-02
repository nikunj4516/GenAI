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


# --------------------------------------------------------------------------- #
# LLM (Groq through LangChain)
# --------------------------------------------------------------------------- #
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
# llama-3.3-70b-versatile / llama-3.1-8b-instant were retired on 16 Aug 2026.
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_REASONING_EFFORT: str = os.getenv("GROQ_REASONING_EFFORT", "low").strip().lower()
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS: int = _int("LLM_MAX_TOKENS", 1024)  # reasoning models spend part of this on thinking
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES: int = _int("LLM_MAX_RETRIES", 2)

# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
# "files" -> .txt / .pdf files inside DATA_DIR (default, matches the assignment)
# "csv"   -> product_reviews_dataset.csv through CSVLoader
DOC_SOURCE: str = os.getenv("DOC_SOURCE", "files").strip().lower()
if DOC_SOURCE not in {"files", "csv"}:
    raise ValueError(f"DOC_SOURCE must be 'files' or 'csv', got {DOC_SOURCE!r}")

DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
CSV_FILENAME = "product_reviews_dataset.csv"

# --------------------------------------------------------------------------- #
# Chunking, embeddings, vector store, retrieval
# --------------------------------------------------------------------------- #
CHUNK_SIZE: int = _int("CHUNK_SIZE", 700)
CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 100)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTORSTORE_DIR: Path = PROJECT_ROOT / "vectorstore"
TOP_K: int = _int("TOP_K", 4)

# --------------------------------------------------------------------------- #
# Conversation memory
# --------------------------------------------------------------------------- #
HISTORY_TRIM_MODE: str = os.getenv("HISTORY_TRIM_MODE", "messages").strip().lower()  # messages | tokens
if HISTORY_TRIM_MODE not in {"messages", "tokens"}:
    raise ValueError(f"HISTORY_TRIM_MODE must be 'messages' or 'tokens', got {HISTORY_TRIM_MODE!r}")
MAX_HISTORY_MESSAGES: int = _int("MAX_HISTORY_MESSAGES", 6)   # 6 messages = 3 question/answer turns
MAX_HISTORY_TOKENS: int = _int("MAX_HISTORY_TOKENS", 800)     # approximate tokens
# Rewrite follow-ups ("explain more") into standalone questions before retrieval.
CONDENSE_QUESTIONS: bool = os.getenv("CONDENSE_QUESTIONS", "true").strip().lower() in {"1", "true", "yes", "on"}

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
LOG_DIR: Path = PROJECT_ROOT / "logs"


def find_csv_path() -> Path:
    """Locate product_reviews_dataset.csv (project folder -> parent GenAI folder -> cwd)."""
    env_path = os.getenv("DATASET_PATH", "").strip()
    candidates = [Path(env_path).expanduser()] if env_path else []
    candidates += [PROJECT_ROOT / CSV_FILENAME, PROJECT_ROOT.parent / CSV_FILENAME, Path.cwd() / CSV_FILENAME]
    for path in candidates:
        if path.is_file():
            return path
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find '{CSV_FILENAME}'. Searched:\n  - {searched}")
