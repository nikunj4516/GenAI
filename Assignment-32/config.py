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
# LLM (Groq through LangChain)
# --------------------------------------------------------------------------- #
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
# llama-3.3-70b-versatile / llama-3.1-8b-instant were retired on 16 Aug 2026.
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_REASONING_EFFORT: str = os.getenv("GROQ_REASONING_EFFORT", "low").strip().lower()
LLM_TEMPERATURE: float = _float("LLM_TEMPERATURE", 0.0)  # agents behave best when deterministic
LLM_MAX_TOKENS: int = _int("LLM_MAX_TOKENS", 1024)       # reasoning models spend part of this on thinking
LLM_TIMEOUT_SECONDS: float = _float("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES: int = _int("LLM_MAX_RETRIES", 2)

# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
AGENT_MAX_ITERATIONS: int = _int("AGENT_MAX_ITERATIONS", 8)           # Think/Act/Observe cycles
AGENT_MAX_SECONDS: float = _float("AGENT_MAX_SECONDS", 120)
TOOL_CALLING_MAX_STEPS: int = _int("TOOL_CALLING_MAX_STEPS", 6)       # Task 6 loop
AGENT_MEMORY_TURNS: int = _int("AGENT_MEMORY_TURNS", 3)               # past Q/A pairs given to the agent

# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
WIKIPEDIA_TOP_K: int = _int("WIKIPEDIA_TOP_K", 2)
WIKIPEDIA_MAX_CHARS: int = _int("WIKIPEDIA_MAX_CHARS", 1500)
SEARCH_MAX_RESULTS: int = _int("SEARCH_MAX_RESULTS", 3)
DEFAULT_TIMEZONE: str = os.getenv("DEFAULT_TIMEZONE", "UTC").strip()

# "files" -> .txt files inside DATA_DIR (sample company documents)
# "csv"   -> product_reviews_dataset.csv through CSVLoader
DOC_SOURCE: str = os.getenv("DOC_SOURCE", "files").strip().lower()
if DOC_SOURCE not in {"files", "csv"}:
    raise ValueError(f"DOC_SOURCE must be 'files' or 'csv', got {DOC_SOURCE!r}")
DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
CSV_FILENAME = "product_reviews_dataset.csv"
CHUNK_SIZE: int = _int("CHUNK_SIZE", 700)
CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 100)
DOC_TOP_K: int = _int("DOC_TOP_K", 3)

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
