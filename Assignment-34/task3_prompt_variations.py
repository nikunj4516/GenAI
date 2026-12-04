"""
PART 1 - Task 3: Prompt Variations

Two prompt variations on the same text:
  1. a SHORT summary (5-6 lines)       2. a BULLET-POINT summary
Compare the outputs (length, shape, what they cover). The summary of Task 2 is added as the reference.

Run:  python PART1_Basic_Summarization/task3_prompt_variations.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.output_parsers import StrOutputParser

import docs
import metrics
import models
import summarizers


def main():
    print("=" * 70)
    print("TASK 3: PROMPT VARIATIONS")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")
    print(f"\nLLM: {models.provider_label()}   |   input: {len(text):,} characters")

    variations = [("Reference (Task 2, ~150 words)", summarizers.prompt_basic()),
                  ("Variation 1: SHORT summary (5-6 lines)", summarizers.prompt_short()),
                  ("Variation 2: BULLET-POINT summary", summarizers.prompt_bullets())]
    outputs = []
    try:
        for name, prompt in variations:
            summary = (prompt | llm | StrOutputParser()).invoke({"text": text}).strip()
            outputs.append((name, summary))
            print(f"\n{name}\n" + "-" * 70 + f"\n{summary}\n" + "-" * 70)
    except Exception as error:
        models.fail_llm(error)

    titles = docs.key_titles()
    print("\nCOMPARISON")
    print(f"  {'summary':<42}{'words':>7}{'lines':>7}{'bullets':>9}{'key titles':>12}")
    for name, summary in outputs:
        got = len(metrics.covered_titles(summary, titles)) if titles else "-"
        print(f"  {name:<42}{metrics.words(summary):>7}{metrics.lines(summary):>7}{metrics.bullets(summary):>9}{str(got) + '/' + str(len(titles)) if titles else '-':>12}")

    short, bullet = outputs[1][1], outputs[2][1]
    print("\nChecks against the instructions:")
    print(f"  {'PASS' if 5 <= metrics.lines(short) <= 6 else 'FAIL'}  short summary has 5-6 lines (it has {metrics.lines(short)})")
    print(f"  {'PASS' if 6 <= metrics.bullets(bullet) <= 8 else 'FAIL'}  bullet summary has 6-8 bullets (it has {metrics.bullets(bullet)})")
    print("\nHOW TO READ THE DIFFERENCE")
    print("  - The short summary is the quickest to read, but it can only keep the very main points.")
    print("  - The bullet summary is easiest to scan and keeps separate facts apart; it usually reads less smoothly.")
    print("  - The longer reference summary has room for more detail and for connecting sentences.")
    print("  The prompt decides the SHAPE and LENGTH of a summary; the content comes from the same text.")


if __name__ == "__main__":
    main()
