"""
quality.py - small, model-independent measurements that help to *observe* output quality.

They never decide that an answer is "good": they only count things a human would also notice
(empty answer, answer copied from the prompt, repeated phrases, expected words present).
"""

import re


def words(text):
    return len(text.split())


def is_empty(text):
    return not text.strip()


def echoes_prompt(answer, prompt):
    """True when most of the answer's words are simply copied from the prompt (a typical weak-model behaviour)."""
    a = re.findall(r"\w+", answer.lower())
    p = set(re.findall(r"\w+", prompt.lower()))
    return len(a) >= 5 and sum(w in p for w in a) / len(a) >= 0.9


def repetition(text):
    """Share of repeated 3-word groups (0.0 = no repetition, 1.0 = the same phrase over and over)."""
    w = re.findall(r"\w+", text.lower())
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 0.0 if not grams else round(1 - len(set(grams)) / len(grams), 2)


def has_expected(text, expected):
    """None when there is no expected word list, else True when ANY expected word appears in the text."""
    if not expected:
        return None
    low = text.lower()
    return any(word in low for word in expected)


def flags(answer, prompt, expected=None):
    """One short string such as 'ok' or 'EMPTY, copies prompt'."""
    found = []
    if is_empty(answer):
        found.append("EMPTY")
    if echoes_prompt(answer, prompt):
        found.append("copies prompt")
    if repetition(answer) >= 0.3:
        found.append("repeats itself")
    if has_expected(answer, expected) is False:
        found.append("expected word missing")
    return ", ".join(found) or "ok"


def clip(text, n=110):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."
