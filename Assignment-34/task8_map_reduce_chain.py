"""
PART 3 - Task 8: Implement the Map-Reduce Summarization Chain

  1. Split the document into chunks with a text splitter (RecursiveCharacterTextSplitter)
  2. load_summarize_chain(llm, chain_type="map_reduce")
  3. Generate the final summary

Run:  python PART3_Map_Reduce_Chain/task8_map_reduce_chain.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import docs
import metrics
import models
import summarizers


def main():
    print("=" * 70)
    print("TASK 8: MAP-REDUCE SUMMARIZATION CHAIN")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    chunks = docs.split_text(text)
    print(f"\nLLM : {models.provider_label()}")
    print(f"1) Split: RecursiveCharacterTextSplitter(chunk_size={config.CHUNK_SIZE}, chunk_overlap={config.CHUNK_OVERLAP})")
    print(f"   {len(text):,} characters -> {len(chunks)} chunks, sizes {[len(c.page_content) for c in chunks]}")
    chain = summarizers.build_chain(llm, "map_reduce")
    print('2) Chain: load_summarize_chain(llm, chain_type="map_reduce", map_prompt=..., combine_prompt=...)')
    print(f"   -> {type(chain).__name__}: MAP summarizes each chunk, REDUCE combines the chunk summaries")

    try:
        result = summarizers.run_method(text, "map_reduce", llm=llm)
    except Exception as error:
        models.fail_llm(error)

    print(f"\n3) FINAL SUMMARY  ({metrics.words(result.summary)} words, {result.seconds:.1f}s)")
    print("-" * 70)
    print(result.summary)
    print("-" * 70)
    expected = len(chunks) + 1
    print(f"LLM calls: {result.llm_calls}  ({len(chunks)} map calls, one per chunk, + 1 reduce call; expected {expected} unless the reduce step had to collapse)")
    biggest = max(len(c.page_content) for c in chunks)
    print(f"Largest prompt of the map step: about {metrics.tokens('x' * biggest) + 150:,} tokens, instead of ~{metrics.tokens(text):,} for the whole text")
    titles = docs.key_titles()
    if titles:
        got = metrics.covered_titles(result.summary, titles)
        print(f"Coverage check: {len(got)} of the {len(titles)} highest-grossing movies are mentioned: {got}")
    ok = result.llm_calls >= len(chunks) + 1 and bool(result.summary)
    print(f"\n{'PASS' if ok else 'FAIL'}: every chunk was summarized and the summaries were combined into one final summary.")
    print("Next: Task 9 shows the intermediate chunk summaries.")


if __name__ == "__main__":
    main()
