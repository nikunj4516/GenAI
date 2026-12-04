"""
PART 3 - Task 9 (optional): Analyze the Map Outputs

  1. Print the intermediate summary of every chunk (the MAP step)
  2. Observe how the REDUCE step combines them

The chain is created with return_intermediate_steps=True, which returns the chunk summaries next to the final summary.
The script also measures how many of the movie titles that appear in the chunk summaries survive into the final summary
(a simple view of what the reduce step keeps and what it drops).

Run:  python PART3_Map_Reduce_Chain/task9_analyze_map_outputs.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import re

import docs
import metrics
import models
import summarizers


def main():
    print("=" * 70)
    print("TASK 9: ANALYZE THE MAP OUTPUTS")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    chunks = docs.split_text(text)
    try:
        result = summarizers.run_method(text, "map_reduce", llm=llm)
    except Exception as error:
        models.fail_llm(error)

    print(f"\nLLM: {models.provider_label()}   |   {len(chunks)} chunks -> {len(result.steps)} chunk summaries -> 1 final summary\n")
    all_titles = re.findall(r"^2\.\d+ (.+?) \(\d{4}\)\.", text, flags=re.M) or docs.key_titles()
    in_map = set()
    for number, (chunk, summary) in enumerate(zip(chunks, result.steps), start=1):
        first = chunk.page_content.strip().splitlines()[0][:90]
        titles_here = metrics.covered_titles(summary, all_titles)
        in_map.update(titles_here)
        print(f"MAP {number}/{len(chunks)}   chunk of {len(chunk.page_content):,} characters, starts: {first!r}")
        print(f"   summary ({metrics.words(summary)} words): {summary}")
        print(f"   movie titles kept: {len(titles_here)}\n")

    print("REDUCE: the chunk summaries are joined and summarized again with the combine prompt")
    total_words = sum(metrics.words(s) for s in result.steps)
    print(f"   input to the reduce step: {total_words} words of chunk summaries -> final summary of {metrics.words(result.summary)} words")
    print("\nFINAL SUMMARY\n" + "-" * 70 + f"\n{result.summary}\n" + "-" * 70)

    kept = metrics.covered_titles(result.summary, sorted(in_map))
    print(f"\nOBSERVATIONS")
    print(f"  Titles named in the chunk summaries: {len(in_map)};  still named in the final summary: {len(kept)}")
    print("  The reduce step has to fit all chunk summaries into one short summary, so it keeps the main points and drops detail;")
    print("  facts that were already left out by the map step are gone for good. Chunk summaries never saw each other, so")
    print("  links between chunks (for example the analysis section comparing movies from different chunks) only survive")
    print("  if the map step mentioned them.")
    ok = len(result.steps) == len(chunks)
    print(f"\n{'PASS' if ok else 'FAIL'}: one intermediate summary per chunk ({len(result.steps)} summaries for {len(chunks)} chunks).")


if __name__ == "__main__":
    main()
