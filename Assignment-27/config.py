"""
config.py - shared settings, prompts' text and test conversations used by every task file.

Values come from a local ".env" file (copy ".env.example" to ".env"). Real environment variables win.
The LLM provider is chosen with LLM_PROVIDER:  "openai" (default) or "ollama".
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

# ------------------------------------------------------------------ model provider
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()        # "openai" or "ollama"
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_TEMPERATURE = os.getenv("OPENAI_TEMPERATURE", "").strip() or None   # not sent unless set
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TEMPERATURE = 0.0

# ------------------------------------------------------------------ data (the movie catalog of the support bot)
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")

# ------------------------------------------------------------------ history limits
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "16"))       # 16 messages = 8 question/answer pairs
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "1000"))         # approximate tokens (about 4 characters each)

# ------------------------------------------------------------------ system prompts
TUTOR_SYSTEM = (
    "You are a friendly Python tutor. Answer in at most four sentences. "
    "Use the earlier messages of the conversation to understand follow-up questions "
    "such as 'give an example' or 'what about ...?'."
)

SUPPORT_SYSTEM = (
    "You are the customer support assistant of CineStream, a (fictional) movie streaming service.\n"
    "Be polite and answer in at most four sentences. Use the earlier messages of the conversation to understand "
    "follow-up questions and to remember what the customer told you (name, order number, problem).\n\n"
    "Company facts (use only these for plans, billing and support):\n"
    "- Plans: Basic 5.99 USD/month (1 screen, SD), Standard 9.99 USD/month (2 screens, HD), "
    "Premium 14.99 USD/month (4 screens, 4K).\n"
    "- Refunds: possible within 7 days after the first payment of a new subscription.\n"
    "- Password: use the 'Forgot password' link on the login page; the reset mail arrives within 10 minutes.\n"
    "- Support hours: 9 am to 6 pm, Monday to Friday. Urgent billing problems can be sent to billing@cinestream.example.\n\n"
    "Movie facts come from the catalog excerpt below. Use only that excerpt for movie details (release date, rating, "
    "runtime, genres, story). If a movie is not in the excerpt, say it is not in the catalog.\n"
    "If you do not know something, say so; never invent facts.\n\n"
    "Catalog excerpt:\n{catalog}"
)

# ------------------------------------------------------------------ test conversations
PLACEHOLDER_TURNS = [                         # Task 2: three turns, each one needs the earlier ones
    "What is a Python list?",
    "How do I add an item to it?",
    "And how do I remove the last item?",
]

TUTOR_FOLLOW_UPS = [                          # Task 5 (the three questions of the assignment)
    {"question": "Explain Python lists", "expected_any": ["list", "ordered", "[", "mutable"]},
    {"question": "Give an example", "expected_any": ["[", "append", "list"]},
    {"question": "What about tuples?", "expected_any": ["tuple", "immutable", "("]},
]

MEMORY_TEST = {                               # Task 4: a fact said in turn 1, then filler turns, then a question
    "fact": "Hi, my name is Nikunj and my order number is 4821.",
    "filler": ["What is a Python list?", "Give an example.", "What about tuples?", "How is a tuple different?"],
    "recent": ("Explain Python sets in one sentence.", "Give an example.", ["set", "{"]),   # follow-up needs the last turn
    "old": ("What is my order number?", "4821"),
}

SUPPORT_DEMO = [                              # Task 6: a support conversation with follow-ups
    "Hi, my name is Priya and my order number is 7310.",
    "Which plan lets me watch on 4 screens?",
    "Tell me about the movie Avatar.",
    "What is its rating?",
    "How long is it?",
    "Can I get a refund for my subscription? I paid 3 days ago.",
    "What is my order number again?",
]
