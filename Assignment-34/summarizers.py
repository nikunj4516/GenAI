"""
summarizers.py - the four summarization methods (Tasks 2, 3, 5, 8, 11, 13).

    prompt       one PromptTemplate -> LLM                       (the whole text in one prompt, written by hand)
    stuff        load_summarize_chain(chain_type="stuff")        (the whole text "stuffed" into one prompt by the chain)
    map_reduce   load_summarize_chain(chain_type="map_reduce")   (summarize every chunk, then combine the summaries)
    refine       load_summarize_chain(chain_type="refine")       (go through the chunks, improving ONE summary step by step)

    summarize_document(text, method="map_reduce")   -> the summary (Task 13)
    run_method(text, method)                        -> Result with the summary, the intermediate steps, number of LLM calls, time

All methods use the same system instruction and the same target length, so that they can be compared fairly.
"""

import os
import sys
import time
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_classic.chains.summarize import load_summarize_chain
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

import docs
import models

SYSTEM = ("You are an expert summarizer. Summarize faithfully: use only information that is in the text, keep names, "
          "numbers and dates exactly as written, and do not add opinions or facts that are not in the text.")


# ------------------------------------------------------------------ the prompts
def prompt_basic(words=config.SUMMARY_WORDS):
    """Task 2: system instruction + placeholder {text}."""
    return PromptTemplate.from_template(
        SYSTEM + f"\n\nWrite a clear summary of the text below in about {words} words, as one or two paragraphs.\n\n"
        "TEXT:\n{text}\n\nSUMMARY:")


def prompt_short():
    """Task 3, variation 1: short summary of 5-6 lines."""
    return PromptTemplate.from_template(
        SYSTEM + "\n\nWrite a SHORT summary of the text below in exactly 5 to 6 lines of plain sentences (no bullet points, "
        "one sentence per line).\n\nTEXT:\n{text}\n\nSHORT SUMMARY:")


def prompt_bullets():
    """Task 3, variation 2: bullet-point summary."""
    return PromptTemplate.from_template(
        SYSTEM + "\n\nWrite a BULLET-POINT summary of the text below: 6 to 8 bullet points, each on its own line, "
        "starting with '- ', each at most one sentence.\n\nTEXT:\n{text}\n\nBULLET-POINT SUMMARY:")


def map_prompt(words=config.CHUNK_SUMMARY_WORDS):
    return PromptTemplate.from_template(
        SYSTEM + f"\n\nThe text below is ONE PART of a longer document. Summarize the key facts of this part in about {words} words.\n\n"
        "PART:\n{text}\n\nSUMMARY OF THIS PART:")


def combine_prompt(words=config.SUMMARY_WORDS):
    return PromptTemplate.from_template(
        SYSTEM + "\n\nBelow are summaries of consecutive parts of ONE document. Combine them into a single coherent summary "
        f"of the whole document of about {words} words. Do not repeat yourself and do not mention 'parts'.\n\n"
        "PART SUMMARIES:\n{text}\n\nFINAL SUMMARY:")


def refine_first_prompt(words=config.SUMMARY_WORDS):
    return PromptTemplate.from_template(
        SYSTEM + f"\n\nThis is the FIRST part of a longer document. Write a summary of it in about {words} words.\n\n"
        "PART:\n{text}\n\nSUMMARY SO FAR:")


def refine_prompt(words=config.SUMMARY_WORDS):
    return PromptTemplate.from_template(
        SYSTEM + "\n\nYou are building ONE summary of a long document, part by part.\n"
        "Summary so far:\n{existing_answer}\n\nNext part of the document:\n{text}\n\n"
        f"Update the summary so that it also covers the important information of the next part. Keep it coherent and about "
        f"{words} words; keep the earlier key points; if the next part adds nothing important, return the summary unchanged.\n\n"
        "UPDATED SUMMARY:")


# ------------------------------------------------------------------ counting LLM calls
class CallCounter(BaseCallbackHandler):
    """Counts how many times the LLM is called."""

    def __init__(self):
        self.calls = 0

    def on_llm_start(self, *args, **kwargs):
        self.calls += 1

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1


@dataclass
class Result:
    method: str
    summary: str
    seconds: float
    llm_calls: int
    chunks: int = 1
    steps: list = field(default_factory=list)       # map_reduce: summaries of the chunks; refine: the summary after every chunk


def _text_of(value):
    if isinstance(value, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in value).strip()
    return str(value).strip()


# ------------------------------------------------------------------ the chains
def build_chain(llm, method, words=config.SUMMARY_WORDS):
    """load_summarize_chain(...) for 'stuff', 'map_reduce' or 'refine'."""
    if method == "stuff":
        return load_summarize_chain(llm, chain_type="stuff", prompt=prompt_basic(words))
    if method == "map_reduce":
        return load_summarize_chain(llm, chain_type="map_reduce", map_prompt=map_prompt(), combine_prompt=combine_prompt(words),
                                    return_intermediate_steps=True)
    if method == "refine":
        return load_summarize_chain(llm, chain_type="refine", question_prompt=refine_first_prompt(words),
                                    refine_prompt=refine_prompt(words), return_intermediate_steps=True)
    raise ValueError(f"Unknown chain type '{method}'.")


def run_method(text, method="map_reduce", llm=None, words=config.SUMMARY_WORDS, chunk_size=None):
    """Summarize `text` with one of the four methods. Returns a Result."""
    method = (method or "").strip().lower().replace("-", "_")
    if method not in config.METHODS:
        raise ValueError(f"method must be one of {config.METHODS} (got '{method}').")
    if not text or not text.strip():
        raise ValueError("The text is empty: there is nothing to summarize.")
    llm = llm or models.get_llm()
    counter = CallCounter()
    started = time.perf_counter()

    if method == "prompt":
        summary = (prompt_basic(words) | llm | StrOutputParser()).invoke({"text": text}, config={"callbacks": [counter]})
        return Result(method, _text_of(summary), time.perf_counter() - started, counter.calls)

    if method == "stuff":
        document = docs.split_text(text, chunk_size=max(len(text), 1) + 1, chunk_overlap=0)     # the WHOLE text as one Document
        out = build_chain(llm, "stuff", words).invoke({"input_documents": document}, config={"callbacks": [counter]})
        return Result(method, _text_of(out["output_text"]), time.perf_counter() - started, counter.calls, chunks=1)

    chunks = docs.split_text(text, chunk_size=chunk_size)
    out = build_chain(llm, method, words).invoke({"input_documents": chunks}, config={"callbacks": [counter]})
    steps = [_text_of(s) for s in out.get("intermediate_steps", [])]
    return Result(method, _text_of(out["output_text"]), time.perf_counter() - started, counter.calls, chunks=len(chunks), steps=steps)


def summarize_document(text, method="map_reduce"):
    """Task 13: summarize `text` with 'prompt', 'stuff', 'map_reduce' or 'refine' and return the summary."""
    return run_method(text, method).summary
