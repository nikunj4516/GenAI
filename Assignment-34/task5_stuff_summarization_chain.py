"""
PART 2 - Task 5: Implement the Stuff Summarization Chain

  1. load_summarize_chain(llm, chain_type="stuff")
  2. Pass the ENTIRE document as input (one Document, no splitting)
  3. Generate the summary

Run:  python PART2_Stuff_Chain/task5_stuff_summarization_chain.py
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
    print("TASK 5: STUFF SUMMARIZATION CHAIN")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    chain = summarizers.build_chain(llm, "stuff")
    print(f"\nLLM   : {models.provider_label()}")
    print('Chain : load_summarize_chain(llm, chain_type="stuff", prompt=<the same prompt as Task 2>)')
    print(f"        -> {type(chain).__name__} with {type(chain.llm_chain).__name__} inside")
    print(f"Input : the entire document as ONE Document: {len(text):,} characters (~{metrics.tokens(text):,} tokens)")

    try:
        result = summarizers.run_method(text, "stuff", llm=llm)
    except Exception as error:
        models.fail_llm(error)

    print(f"\nSTUFF CHAIN SUMMARY  ({metrics.words(result.summary)} words, {result.seconds:.1f}s, {result.llm_calls} LLM call)")
    print("-" * 70)
    print(result.summary)
    print("-" * 70)
    titles = docs.key_titles()
    if titles:
        got = metrics.covered_titles(result.summary, titles)
        print(f"Coverage check: {len(got)} of the {len(titles)} highest-grossing movies are mentioned: {got}")
    ok = result.llm_calls == 1 and bool(result.summary)
    print(f"\n{'PASS' if ok else 'FAIL'}: one LLM call produced the summary of the whole document.")
    print("Next: Task 6 compares it with the prompt-only summary.")


if __name__ == "__main__":
    main()
