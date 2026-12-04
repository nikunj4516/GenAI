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
LLM_TEMPERATURE: float = _float("LLM_TEMPERATURE", 0.0)  # maths wants deterministic output
LLM_MAX_TOKENS: int = _int("LLM_MAX_TOKENS", 1536)       # reasoning models spend part of this on thinking
LLM_TIMEOUT_SECONDS: float = _float("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES: int = _int("LLM_MAX_RETRIES", 2)

# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
AGENT_MAX_ITERATIONS: int = _int("AGENT_MAX_ITERATIONS", 10)  # Think/Act/Observe cycles per problem
AGENT_MAX_SECONDS: float = _float("AGENT_MAX_SECONDS", 120)
MEMORY_TURNS: int = _int("MEMORY_TURNS", 5)                   # previous problems kept as context

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
LOG_DIR: Path = PROJECT_ROOT / "logs"
