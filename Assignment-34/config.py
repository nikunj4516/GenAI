"""
config.py - shared settings used by every task file.

Values come from a local ".env" file (copy ".env.example" to ".env"). Real environment variables win.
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

# ------------------------------------------------------------------ LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()          # openai | ollama | groq
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_TEMPERATURE = os.getenv("OPENAI_TEMPERATURE", "").strip() or None      # not sent unless set
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))                     # Ollama's default window is small and cuts long text silently
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_BASE = os.getenv("GROQ_API_BASE") or None                            # only for tests / proxies

# ------------------------------------------------------------------ document (made from Movie_recommendation.csv by prepare_data.py)
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")
DOCUMENT_FILE = os.path.join(ROOT, "data", "science_fiction_report.txt")
KEY_FACTS_FILE = os.path.join(ROOT, "data", "key_facts.json")

# ------------------------------------------------------------------ summarization settings
CHUNK_SIZE = 3000                  # characters per chunk for map_reduce / refine (about 750 tokens)
CHUNK_OVERLAP = 200
SUMMARY_WORDS = 150                # target length of a final summary, the same for every method (fair comparison)
CHUNK_SUMMARY_WORDS = 80           # target length of a summary of one chunk (map step)
METHODS = ("prompt", "stuff", "map_reduce", "refine")
