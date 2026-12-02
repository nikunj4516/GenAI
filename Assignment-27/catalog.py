"""
catalog.py - the movie catalog (data/Movie_recommendation.csv) used by the customer support bot of Task 6.

    Catalog().find(text)      -> movies whose title is mentioned in `text`
    Catalog().excerpt(movies) -> the facts of those movies as text for the prompt
"""

import csv
import json
import re

import config


def _names(json_text):
    """'[{"id": 28, "name": "Action"}, ...]' -> 'Action, ...'"""
    try:
        return ", ".join(item["name"] for item in json.loads(json_text))
    except (ValueError, KeyError, TypeError):
        return ""


class Catalog:
    def __init__(self, path=config.CSV_FILE):
        with open(path, encoding="utf-8", newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r.get("title")]
        # longest titles first, so "Avatar: The Way of Water" wins over "Avatar"; very short titles are ignored
        self._by_title = sorted({r["title"].strip().lower(): r for r in self.rows if len(r["title"].strip()) >= 4}.items(),
                                key=lambda kv: -len(kv[0]))

    def find(self, text, limit=2):
        """Movies whose title appears in the text (whole words, case-insensitive)."""
        text = text.lower()
        found = []
        for title, row in self._by_title:
            if re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", text):
                found.append(row)
                text = text.replace(title, " ")            # do not match a shorter title inside a longer one
                if len(found) == limit:
                    break
        return found

    @staticmethod
    def facts(row):
        overview = " ".join((row.get("overview") or "").split())
        return (
            f"- {row['title']} | released {row.get('release_date') or 'unknown'} | rating {row.get('vote_average')}/10 "
            f"({row.get('vote_count')} votes) | runtime {row.get('runtime') or 'unknown'} min | "
            f"genres: {_names(row.get('genres', ''))} | tagline: {row.get('tagline') or '-'} | story: {overview[:260]}"
        )

    def excerpt(self, rows):
        return "\n".join(self.facts(r) for r in rows) if rows else "(no movie has been mentioned yet)"
