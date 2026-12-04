"""
metrics.py - simple measurements used to compare summaries (Tasks 3, 6, 9, 12).

These are rough, transparent numbers; they do not replace reading the summaries.
    words(text) / lines(text) / bullets(text)     size and shape of a summary
    covered_titles(summary, titles)               which of the given movie titles the summary mentions
    tokens(text)                                  estimated tokens (characters / 4)
"""

import re


def words(text):
    return len(text.split())


def lines(text):
    return len([l for l in text.strip().splitlines() if l.strip()])


def bullets(text):
    return len([l for l in text.splitlines() if re.match(r"\s*[-*•]\s+\S", l) or re.match(r"\s*\d+[.)]\s+\S", l)])


def covered_titles(summary, titles):
    low = summary.lower()
    return [t for t in titles if t.lower() in low]


def tokens(text):
    return len(text) // 4 + 1
