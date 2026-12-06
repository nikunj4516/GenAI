"""
movies.py - reads data/Movie_recommendation.csv and builds the movie prompts used by the tasks.

    get_movies()       -> list of dicts {title, overview, genres, year} for config.MOVIE_TITLES (taken from the CSV)
    movie_prompts()    -> (prompt text, expected words) pairs built from those movies
"""

import ast
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config


def _genre_names(cell):
    """The genres column holds text like [{"id": 28, "name": "Action"}, ...]."""
    try:
        return [g["name"] for g in ast.literal_eval(cell)]
    except (ValueError, SyntaxError, TypeError):
        return []


def get_movies(titles=None):
    """The movies from the CSV file (title, overview, genres, year). Stops with a clear error when the file is missing."""
    import pandas as pd

    if not os.path.exists(config.CSV_FILE):
        print(f"\n{config.CSV_FILE} not found.\n  -> Put 'Movie_recommendation.csv' into the data/ folder.")
        sys.exit(1)
    table = pd.read_csv(config.CSV_FILE)
    table = table.dropna(subset=["title", "overview"])
    movies = []
    for title in titles or config.MOVIE_TITLES:
        rows = table[table["title"] == title]
        if rows.empty:
            continue
        row = rows.iloc[0]
        movies.append({
            "title": row["title"],
            "overview": " ".join(str(row["overview"]).split()),
            "genres": _genre_names(row["genres"]),
            "year": str(row["release_date"])[:4],
        })
    if not movies:
        raise ValueError("None of the configured movies were found in the CSV file.")
    return movies


def movie_prompts():
    """Prompts built from the CSV: [(prompt, [words a good answer contains] or None), ...]."""
    prompts = []
    for movie in get_movies():
        prompts.append((f"Summarize this movie description in one sentence: {movie['overview']}", None))
    first = get_movies()[0]
    prompts.append((f"Name the main genre of the movie '{first['title']}'. Description: {first['overview']}",
                    [g.lower() for g in first["genres"]]))
    return prompts


# Task 7-10: the jobs given to the chat prompt. (instruction, words a good answer contains or None)
JOBS = [
    ("Summarize the movie in one sentence.", None),
    ("Name the main genre of the movie in one or two words.", "genres"),
]


def movie_inputs(count=5):
    """Inputs for the movie prompt templates: [({'task','title','overview'}, expected words or None), ...].

    The first movies get the summary job, the last one gets the genre job (its CSV genres are the expected words)."""
    movies = get_movies()
    items = []
    for movie in movies[: max(1, count - 1)]:
        items.append(({"task": JOBS[0][0], "title": movie["title"], "overview": movie["overview"]}, None))
    last = movies[0]
    items.append(({"task": JOBS[1][0], "title": last["title"], "overview": last["overview"]},
                  [g.lower() for g in last["genres"]]))
    return items
