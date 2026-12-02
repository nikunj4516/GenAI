"""
config.py - shared settings and test data used by every task file.

Values come from a local ".env" file (copy ".env.example" to ".env"). Real environment variables win.
Both models are always available side by side: the model is chosen per question ("openai" or "ollama").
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

# ------------------------------------------------------------------ models
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_TEMPERATURE = os.getenv("OPENAI_TEMPERATURE", "").strip() or None    # not sent unless set
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TEMPERATURE = 0.0
MODEL_TYPES = ("openai", "ollama")

# ------------------------------------------------------------------ conversation memory (Task 3, 7, 8)
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))         # 12 messages = 6 question/answer pairs

# ------------------------------------------------------------------ the assistant's role (system message)
SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable Q&A assistant. "
    "Answer the user's question clearly and correctly in at most 4 sentences. "
    "If you are not sure about something, say so instead of guessing. "
    "Use the earlier messages of the conversation, if there are any, to understand follow-up questions."
)

# ------------------------------------------------------------------ test data
QUESTIONS = [                              # Task 2 / 5 / 6: five different kinds of questions
    "What is the capital of Australia?",
    "Explain what photosynthesis is in simple words.",
    "What is the difference between a list and a tuple in Python?",
    "Who wrote the play Romeo and Juliet?",
    "Give me three tips to prepare for a job interview.",
]

FOLLOW_UP_CONVERSATION = [                 # Task 3: each question depends on the earlier answers
    "What is the capital of Australia?",
    "How many people live there?",         # "there" = the capital from the first answer
    "And what is the capital of its neighbour, New Zealand?",
    "Which of the two cities is bigger?",  # needs both answers
]
