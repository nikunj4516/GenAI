"""
PART 4 - Task 11: Implement the Refine Summarization Chain

  1. load_summarize_chain(llm, chain_type="refine")
  2. Generate the summary iteratively: the first chunk makes the first summary, every next chunk refines it

return_intermediate_steps=True returns the summary after every step, so the growth of the summary can be printed.

Run:  python PART4_Refine_Chain/task11_refine_chain.py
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
    print("TASK 11: REFINE SUMMARIZATION CHAIN")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    chunks = docs.split_text(text)
    chain = summarizers.build_chain(llm, "refine")
    print(f"\nLLM  : {models.provider_label()}")
    print(f"Split: {len(text):,} characters -> {len(chunks)} chunks (chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    print('Chain: load_summarize_chain(llm, chain_type="refine", question_prompt=..., refine_prompt=...)')
    print(f"       -> {type(chain).__name__}: chunk 1 -> first summary; summary + chunk k -> refined summary")

    try:
        result = summarizers.run_method(text, "refine", llm=llm)
    except Exception as error:
        models.fail_llm(error)

    print("\nTHE SUMMARY AFTER EVERY STEP")
    for number, summary in enumerate(result.steps, start=1):
        label = "first summary" if number == 1 else "refined"
        print(f"\n  Step {number}/{len(chunks)} ({label}, {metrics.words(summary)} words)\n  " + summary.replace("\n", "\n  "))

    print(f"\nFINAL REFINED SUMMARY  ({metrics.words(result.summary)} words, {result.seconds:.1f}s, {result.llm_calls} LLM calls)")
    print("-" * 70)
    print(result.summary)
    print("-" * 70)
    titles = docs.key_titles()
    if titles:
        got = metrics.covered_titles(result.summary, titles)
        print(f"Coverage check: {len(got)} of the {len(titles)} highest-grossing movies are mentioned: {got}")
    print(f"The {result.llm_calls} calls run one after another: each needs the previous summary, so refine cannot be parallelized.")
    ok = result.llm_calls == len(chunks) and bool(result.summary)
    print(f"\n{'PASS' if ok else 'FAIL'}: one LLM call per chunk ({result.llm_calls} calls for {len(chunks)} chunks), final summary produced.")
    print("Next: Task 12 compares all four methods.")


if __name__ == "__main__":
    main()
