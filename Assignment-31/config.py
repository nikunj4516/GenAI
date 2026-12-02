"""
config.py - shared settings and test data used by every task file.

Values come from a local ".env" file (copy ".env.example" to ".env"). Real environment variables win.
The provider (chat model + embeddings) is chosen with LLM_PROVIDER:  "openai" (default) or "ollama".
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
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_TEMPERATURE = os.getenv("OPENAI_TEMPERATURE", "").strip() or None   # not sent unless set
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TEMPERATURE = 0.0

# ------------------------------------------------------------------ documents
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")           # the source data (see prepare_data.py)
DOCS_DIR = os.path.join(ROOT, "data", "pdfs")                               # the PDF documents used by the chatbot

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
RETRIEVER_K = 4
VECTORSTORE_DIR = os.path.join(ROOT, "vectorstores")

# ------------------------------------------------------------------ conversation memory
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "8"))        # 8 messages = 4 question/answer pairs
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "1500"))         # approximate tokens (about 4 characters each)
NOT_FOUND_ANSWER = "I don't know based on the PDF."

# ------------------------------------------------------------------ test data
RETRIEVAL_QUERIES = [                     # Tasks 3-4: (question, text that the best chunks must contain)
    ("Which movie is about a paraplegic Marine sent to the moon Pandora?", "Avatar"),
    ("Which superhero fights criminals in Gotham City?", "Batman"),
    ("A toy cowboy and a space ranger come to life", "Toy Story"),
    ("Which movie is about a ship that hit an iceberg?", "Titanic"),
]

SAMPLE_QUESTION = "What is the runtime of Avatar?"

# Task 9 scenarios. Each turn: the question, a keyword check on the answer, and (for follow-ups) the entity the
# standalone question must mention, which proves that the context was preserved.
SCENARIOS = [
    {
        "name": "Avatar: factual question, follow-up, clarification",
        "turns": [
            {"kind": "initial factual question", "question": "Which movie is about a paraplegic Marine sent to the moon Pandora?",
             "expected_any": ["Avatar"], "source_title": "Avatar"},
            {"kind": "follow-up referencing the previous answer", "question": "What is its runtime?",
             "expected_any": ["162"], "source_title": "Avatar", "standalone_must_mention": "Avatar"},
            {"kind": "clarification question", "question": "Explain more about the story.",
             "expected_any": ["Pandora", "Marine", "alien"], "source_title": "Avatar", "standalone_must_mention": "Avatar"},
        ],
    },
    {
        "name": "Titanic: factual question, follow-up, clarification",
        "turns": [
            {"kind": "initial factual question", "question": "Tell me about the movie Titanic.",
             "expected_any": ["Titanic"], "source_title": "Titanic"},
            {"kind": "follow-up referencing the previous answer", "question": "Which companies produced it?",
             "expected_any": ["Paramount", "Fox", "Lightstorm"], "source_title": "Titanic", "standalone_must_mention": "Titanic"},
            {"kind": "clarification question", "question": "Can you say more about the plot?",
             "expected_any": ["Rose", "ship", "story", "love"], "source_title": "Titanic", "standalone_must_mention": "Titanic"},
        ],
    },
]

UNKNOWN_QUESTIONS = [                     # must be answered with "I don't know" (not in the PDFs)
    "What is the capital of France?",
    "Who directed Avatar?",               # the PDFs have no director information
]

TRIM_TEST = {                             # Task 8: the first movie is only remembered when the limit is large enough
    "turns": ["Tell me about the movie Avatar.", "Tell me about the movie Titanic.", "Tell me about the movie Inception."],
    "question": "What is the runtime of the first movie I asked about?",
    "expected": "162",
}

ASSISTANT_DEMO = [                        # Task 10
    "Which movie is about a paraplegic Marine sent to the moon Pandora?",
    "What is its rating?",
    "Explain more about the story.",
    "What about the movie Titanic?",
    "And how long is it?",
    "Who directed it?",
    "Going back to Avatar, which companies produced it?",
]
