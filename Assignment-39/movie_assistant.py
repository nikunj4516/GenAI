"""
movie_assistant.py - the logic of the GenAI Movie Assistant (no Streamlit in here, so it can be tested on its own).

    load_movies()                       -> pandas DataFrame from data/Movie_recommendation.csv
    search(movies, query, ...)          -> the best matching movies (keyword score + your filters)
    build_messages(query, rows)         -> system + human messages that ground the LLM in those movies only
    resolve_provider(settings)          -> "openai" | "huggingface" | "none"
    ask_llm(provider, messages, settings) -> the answer text
    detect_platform(env, path)          -> where the app is running (Streamlit Community Cloud / Hugging Face Spaces / local)

The app answers ONLY from the movies it retrieved (retrieval-augmented generation), so the AI cannot invent titles.
"""

from __future__ import annotations

import json
import math
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "data", "Movie_recommendation.csv")

MAX_QUERY_CHARS = 300
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
STOPWORDS = set("a an the and or of to in on for with about me my i want some any movie movies film films like something "
                "show watch good great best is are was be that this it at from by as".split())

# Everyday words -> the genre they mean (a match with the movie's genre counts more than a word in the text).
GENRE_WORDS = {
    "funny": "Comedy", "comedy": "Comedy", "hilarious": "Comedy", "laugh": "Comedy",
    "animated": "Animation", "animation": "Animation", "cartoon": "Animation",
    "family": "Family", "kids": "Family", "children": "Family",
    "scary": "Horror", "horror": "Horror", "creepy": "Horror",
    "romantic": "Romance", "romance": "Romance", "love": "Romance",
    "space": "Science Fiction", "alien": "Science Fiction", "aliens": "Science Fiction", "scifi": "Science Fiction",
    "futuristic": "Science Fiction", "robot": "Science Fiction", "robots": "Science Fiction",
    "war": "War", "heist": "Crime", "crime": "Crime", "gangster": "Crime", "thriller": "Thriller", "suspense": "Thriller",
    "documentary": "Documentary", "western": "Western", "cowboy": "Western", "musical": "Music", "music": "Music",
    "mystery": "Mystery", "detective": "Mystery", "fantasy": "Fantasy", "magic": "Fantasy", "adventure": "Adventure",
    "historical": "History", "history": "History", "drama": "Drama", "action": "Action",
}

SYSTEM_PROMPT = (
    "You are a friendly movie recommendation assistant. You are given a user's request and a numbered list of candidate movies "
    "from a database. Recommend the movies that fit the request best, ONLY from that list - never mention a movie that is not in it. "
    "For each recommended movie write its title, its year and one short reason. Keep the whole answer under 120 words. "
    "If none of the movies fits, say so honestly."
)


# ------------------------------------------------------------------ data
def load_movies(path: str | None = None) -> pd.DataFrame:
    """The movie table with parsed genres, keywords and year. Raises FileNotFoundError with a clear message."""
    path = path or CSV_FILE
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Keep 'Movie_recommendation.csv' in the data/ folder of the repository.")
    table = pd.read_csv(path, usecols=["title", "overview", "tagline", "genres", "keywords", "release_date",
                                       "vote_average", "vote_count", "runtime"])
    table = table.dropna(subset=["title"]).copy()
    table["overview"] = table["overview"].fillna("")
    table["tagline"] = table["tagline"].fillna("")
    table["genre_list"] = table["genres"].map(_names)
    table["keyword_list"] = table["keywords"].map(_names)
    table["year"] = pd.to_datetime(table["release_date"], errors="coerce").dt.year.fillna(0).astype(int)
    table["vote_count"] = table["vote_count"].fillna(0).astype(int)
    table["vote_average"] = table["vote_average"].fillna(0.0)
    return table.drop(columns=["genres", "keywords", "release_date"]).reset_index(drop=True)


def _names(cell) -> list:
    try:
        return [item["name"] for item in json.loads(cell)]
    except (ValueError, TypeError, KeyError):
        return []


def all_genres(movies: pd.DataFrame) -> list:
    return sorted({g for genres in movies["genre_list"] for g in genres})


# ------------------------------------------------------------------ retrieval
def tokens(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def search(movies: pd.DataFrame, query: str, genres=None, min_rating: float = 0.0, min_votes: int = 0,
           years=None, top_k: int = 5) -> tuple:
    """(rows, note). rows = DataFrame of at most top_k movies. note says how they were chosen ('' when the query matched).

    Score of a movie = 4 per genre the query asks for (funny -> Comedy, space -> Science Fiction, ...) + 3 per query word in the
    title + 2 per word in its genres/keywords + 1 per word in overview/tagline.
    Ties are broken by rating weighted with the number of votes. Without any matching word, the best rated movies
    of the chosen filters are returned and the note says so."""
    pool = movies
    if genres:
        wanted = set(genres)
        pool = pool[pool["genre_list"].map(lambda g: bool(wanted & set(g)))]
    pool = pool[(pool["vote_average"] >= min_rating) & (pool["vote_count"] >= min_votes)]
    if years:
        pool = pool[(pool["year"] >= years[0]) & (pool["year"] <= years[1])]
    if pool.empty:
        return pool, "No movie matches these filters - loosen them in the sidebar."

    words = tokens(query)
    asked = {GENRE_WORDS[w] for w in words if w in GENRE_WORDS}
    pool = pool.assign(_quality=pool["vote_average"] * pool["vote_count"].map(lambda v: math.log10(v + 10)))
    if words:
        def score(row) -> int:
            title, extra, text = set(tokens(row["title"])), set(tokens(" ".join(row["genre_list"] + row["keyword_list"]))), \
                set(tokens(row["overview"] + " " + row["tagline"]))
            return (sum(3 * (w in title) + 2 * (w in extra) + (w in text) for w in words)
                    + 4 * len(asked & set(row["genre_list"])))

        scored = pool.assign(_score=pool.apply(score, axis=1))
        matched = scored[scored["_score"] > 0].sort_values(["_score", "_quality"], ascending=False)
        if not matched.empty:
            return matched.head(top_k).drop(columns=["_score", "_quality"]), ""
    best = pool.sort_values("_quality", ascending=False).head(top_k).drop(columns=["_quality"])
    note = "No movie matched your words, so these are the best rated ones for your filters." if words else \
        "No search words given, so these are the best rated movies for your filters."
    return best, note


# ------------------------------------------------------------------ the LLM
def describe(row) -> str:
    return (f"{row['title']} ({row['year'] or 'year unknown'}) - genres: {', '.join(row['genre_list']) or 'n/a'} - "
            f"rating {row['vote_average']:.1f}/10 - {row['overview'][:350]}")


def build_messages(query: str, rows: pd.DataFrame) -> list:
    """[(role, text), ...] for the LLM: the system rules and the user's request with the numbered candidate list."""
    candidates = "\n".join(f"{n}. {describe(row)}" for n, (_, row) in enumerate(rows.iterrows(), start=1))
    human = f"User request: {query.strip() or 'a good movie'}\n\nCandidate movies:\n{candidates}"
    return [("system", SYSTEM_PROMPT), ("user", human)]


def _clean(value) -> str:
    value = ("" if value is None else str(value)).strip()
    return "" if value.startswith("your-") else value


def resolve_provider(settings: dict) -> str:
    """'openai', 'huggingface' or 'none' from the settings (LLM_PROVIDER = auto | openai | huggingface | none)."""
    wanted = _clean(settings.get("LLM_PROVIDER")).lower() or "auto"
    has_openai = bool(_clean(settings.get("OPENAI_API_KEY")))
    has_hf = bool(_clean(settings.get("HF_TOKEN")) or _clean(settings.get("HF_ENDPOINT_URL")))
    if wanted == "none":
        return "none"
    if wanted == "openai":
        return "openai" if has_openai else "none"
    if wanted in ("huggingface", "hf"):
        return "huggingface" if has_hf else "none"
    return "openai" if has_openai else ("huggingface" if has_hf else "none")


def redact(text: str, settings: dict) -> str:
    """Remove every secret value from a text (error messages must never show a key)."""
    for name in ("OPENAI_API_KEY", "HF_TOKEN"):
        secret = _clean(settings.get(name))
        if secret:
            text = text.replace(secret, "***")
    return re.sub(r"(sk-|hf_)[A-Za-z0-9_\-]{8,}", r"\1***", text)


def ask_llm(provider: str, messages: list, settings: dict) -> str:
    """The answer of the chosen provider. Raises the provider's own exception on failure (the app explains it)."""
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=_clean(settings.get("OPENAI_MODEL")) or DEFAULT_OPENAI_MODEL,
                         api_key=_clean(settings.get("OPENAI_API_KEY")), timeout=45, max_retries=1)
        return str(llm.invoke(messages).content).strip()
    if provider == "huggingface":
        from huggingface_hub import InferenceClient

        endpoint = _clean(settings.get("HF_ENDPOINT_URL"))
        client = InferenceClient(model=endpoint or _clean(settings.get("HF_MODEL")) or DEFAULT_HF_MODEL,
                                 token=_clean(settings.get("HF_TOKEN")) or None, timeout=45)
        reply = client.chat_completion(messages=[{"role": role, "content": text} for role, text in messages], max_tokens=350)
        return (reply.choices[0].message.content or "").strip()
    raise ValueError("No LLM provider is configured.")


def explain_error(error: Exception, settings: dict) -> str:
    """A short, safe message (no secrets) that says what to check."""
    name, text = type(error).__name__, redact(str(error), settings)
    low = text.lower()
    if "401" in text or "invalid api key" in low or name.endswith("AuthenticationError") or "unauthorized" in low:
        hint = "The key/token was rejected. Check it in the app's secrets."
    elif "404" in text or "not found" in low or "not supported" in low:
        hint = "The model was not found or is not served. Change OPENAI_MODEL / HF_MODEL in the secrets."
    elif "429" in text or "rate limit" in low or "quota" in low:
        hint = "Rate limit or no credit left at the LLM provider."
    elif "timed out" in low or "timeout" in low or "connection" in low:
        hint = "The LLM provider did not answer in time. Try again."
    else:
        hint = "See the message above."
    return f"The AI answer failed ({name}): {text[:250]}\n{hint}"


# ------------------------------------------------------------------ where does the app run?
def detect_platform(env=None, path: str | None = None) -> tuple:
    """(platform name, detail). Heuristic: Hugging Face sets SPACE_ID; Streamlit Community Cloud runs the code under /mount/src."""
    env = os.environ if env is None else env
    path = (path or HERE).replace("\\", "/")
    if env.get("SPACE_ID"):
        return "Hugging Face Spaces", env["SPACE_ID"]
    if path.startswith("/mount/src"):
        return "Streamlit Community Cloud", path.split("/")[3] if len(path.split("/")) > 3 else "repository"
    return "Local computer", ""
