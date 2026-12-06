"""
config.py - shared settings and test data used by every task file.

Values come from a local ".env" file (copy ".env.example" to ".env"). Real environment variables win.

Three HuggingFace models are used (all open-source):
  * google/flan-t5-base              local, "text2text" model (250M parameters, runs on a normal CPU)
  * Qwen/Qwen2.5-0.5B-Instruct       local, small CHAT model (has a chat template, needed for ChatHuggingFace)
  * mistralai/Mistral-7B-Instruct    remote through the HuggingFace Inference API (too big for most laptops); optional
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
for _name in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    if os.environ.get(_name, "").startswith("your-"):      # the placeholder from .env.example must never be sent to the Hub
        del os.environ[_name]
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def _token(*names):
    """First real value among the given environment variables (placeholders from .env.example are ignored)."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value and not value.startswith("your-"):
            return value
    return None


# ------------------------------------------------------------------ HuggingFace
HF_TOKEN = _token("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN")
HF_SEQ2SEQ_MODEL = os.getenv("HF_SEQ2SEQ_MODEL", "google/flan-t5-base")
HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
HF_REMOTE_MODEL = os.getenv("HF_REMOTE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
HF_ENDPOINT_URL = os.getenv("HF_ENDPOINT_URL", "").strip() or None
HF_MAX_NEW_TOKENS = int(os.getenv("HF_MAX_NEW_TOKENS", "120"))

# ------------------------------------------------------------------ OpenAI (optional, Task 5 only)
OPENAI_API_KEY = _token("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_TEMPERATURE = os.getenv("OPENAI_TEMPERATURE", "").strip() or None      # not sent unless set

# ------------------------------------------------------------------ data
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")
MOVIE_TITLES = ["Avatar", "Inception", "Titanic", "Toy Story", "The Matrix"]  # movies taken from the CSV for the prompts

# ------------------------------------------------------------------ test prompts
SIMPLE_PROMPT = "What is the capital of Australia?"          # Task 2

# Task 3 / 6: (question, words that a correct answer contains - or None when there is no single right answer)
GENERAL_PROMPTS = [
    ("What is the capital of Australia?", ["canberra"]),
    ("Who wrote the play Romeo and Juliet?", ["shakespeare"]),
    ("Translate to German: Good morning, how are you?", ["guten morgen"]),
    ("Explain what photosynthesis is in one sentence.", ["light", "sun", "plant"]),
    ("Write a two-line poem about the sea.", None),
]

# The assistant's role, used by the chat-template tasks (7-10)
SYSTEM_MESSAGE = (
    "You are a friendly movie expert. Answer in at most 3 short sentences. "
    "Use only the movie information you are given."
)
