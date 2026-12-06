"""
config.py - shared settings used by every task file.

Values come from an optional local ".env" file (copy ".env.example" to ".env"). Real environment variables win.
The assistant runs locally: Ollama serves CodeLlama on your own computer, no API key is needed.
"""

import os
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore")


def _load_env_file(path):
    """Tiny .env reader: KEY=VALUE lines."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(os.path.join(ROOT, ".env"))


def _number(name, default, cast):
    try:
        return cast(os.getenv(name, default))
    except ValueError:
        return cast(default)


# ------------------------------------------------------------------ model (Ollama + CodeLlama)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "codellama:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TEMPERATURE = _number("OLLAMA_TEMPERATURE", "0.2", float)
OLLAMA_NUM_CTX = _number("OLLAMA_NUM_CTX", "4096", int)
OLLAMA_MAX_TOKENS = _number("OLLAMA_MAX_TOKENS", "1024", int)
OLLAMA_TIMEOUT = 600                      # seconds; a 7B model on a CPU can be slow

# ------------------------------------------------------------------ assistant
MAX_INPUT_CHARS = _number("MAX_INPUT_CHARS", "6000", int)
FORMAT_RETRIES = 1                        # how many times the assistant asks again when the answer ignores the format

# ------------------------------------------------------------------ data (used by the sample code in samples.py)
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")
