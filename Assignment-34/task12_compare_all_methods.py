"""
PART 4 - Task 12: Comparison of All Summarization Methods

Runs prompt-based, stuff, map-reduce and refine on the same document with the same instruction and target length, and
compares them on
  * summary quality           (key-title coverage as a rough proxy, plus an LLM score 1-5, plus YOUR reading of the summaries)
  * coherence                 (LLM score 1-5 for how smoothly the summary reads; an LLM opinion, noisy, not a fact)
  * suitability for long documents  (largest prompt each method sends vs the context window: no LLM needed)
and also prints time and number of LLM calls.

Run:  python PART4_Refine_Chain/task12_compare_all_methods.py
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

JUDGE = ("Rate the following summary of a report on science fiction movies. {criterion} "
         "Give a score from 1 to 5 (5 = best). Reply with the single digit only.\n\nSUMMARY:\n{summary}\n\nSCORE:")
CRITERIA = {"quality": "Criterion: how well it covers the main points of a long catalogue report, accurately and without padding.",
            "coherence": "Criterion: how coherent it is: it reads as one smooth, well-organized text, not as a list of disconnected pieces."}


def judge(llm, criterion, summary):
    """LLM score 1-5, or None if the answer has no digit."""
    answer = llm.invoke(JUDGE.format(criterion=CRITERIA[criterion], summary=summary)).content
    answer = summarizers._text_of(answer)
    match = re.search(r"[1-5]", answer)
    return int(match.group()) if match else None


def largest_prompt_tokens(method, text, chunks):
    """Largest prompt (in estimated tokens) that the method sends to the LLM."""
    base = metrics.tokens(summarizers.SYSTEM) + 100
    if method in ("prompt", "stuff"):
        return base + metrics.tokens(text)
    biggest_chunk = max(metrics.tokens(c.page_content) for c in chunks)
    if method == "map_reduce":
        return base + max(biggest_chunk, config.CHUNK_SUMMARY_WORDS * 2 * len(chunks))
    return base + biggest_chunk + config.SUMMARY_WORDS * 2             # refine: summary so far + one chunk


def main():
    print("=" * 70)
    print("TASK 12: COMPARISON OF ALL SUMMARIZATION METHODS")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")
    chunks = docs.split_text(text)
    titles = docs.key_titles()
    print(f"\nLLM: {models.provider_label()}   |   document: {len(text):,} characters, {len(chunks)} chunks   |   target: ~{config.SUMMARY_WORDS} words each")

    results = {}
    try:
        for method in config.METHODS:
            print(f"  running {method} ...")
            results[method] = summarizers.run_method(text, method, llm=llm)
        scores = {m: {c: judge(llm, c, r.summary) for c in CRITERIA} for m, r in results.items()}
    except Exception as error:
        models.fail_llm(error)

    for method, r in results.items():
        print(f"\n{method.upper().replace('_', '-')} SUMMARY  ({metrics.words(r.summary)} words)\n" + "-" * 70 + f"\n{r.summary}\n" + "-" * 70)

    print("\n" + "=" * 70 + "\nCOMPARISON TABLE\n" + "=" * 70)
    header = f"  {'method':<12}{'words':>6}{'seconds':>9}{'calls':>7}{'key titles':>12}{'quality*':>10}{'coherence*':>12}{'largest prompt':>16}"
    print(header)
    for method, r in results.items():
        got = f"{len(metrics.covered_titles(r.summary, titles))}/{len(titles)}" if titles else "-"
        q, c = scores[method]["quality"], scores[method]["coherence"]
        print(f"  {method:<12}{metrics.words(r.summary):>6}{r.seconds:>9.1f}{r.llm_calls:>7}{got:>12}{str(q):>10}{str(c):>12}{'~' + format(largest_prompt_tokens(method, text, chunks), ',') + ' tok':>16}")
    print("  * score 1-5 given by the same LLM: an opinion that varies between runs. Judge the summaries above yourself too.")
    print("  'key titles' = how many of the 8 highest-grossing movies of the report appear (a rough measure of coverage).")
    print("  'largest prompt' = the biggest single prompt the method sends (estimated tokens): what must fit into the context window.")

    print("\nSUITABILITY FOR LONG DOCUMENTS (follows from how each method works)")
    print("  prompt / stuff : the whole text must fit into ONE prompt -> limited by the context window.")
    print("  map-reduce     : prompts stay chunk-sized -> any length; chunk summaries are independent (parallelizable in principle).")
    print("  refine         : prompts stay chunk-sized -> any length; strictly sequential (each step needs the previous summary), so it cannot be parallelized.")
    print("\nHOW TO INTERPRET THE RESULTS")
    print("  - Quality and coherence: prompt and stuff see the whole text at once, so they normally read most smoothly while the")
    print("    text fits. Refine carries a running summary, so it tends to stay coherent and ordered. Map-reduce loses links between")
    print("    chunks, so it can read as a combination of pieces. Your own run decides: compare the four summaries above.")
    print("  - Cost/speed: prompt and stuff = 1 call; refine = one call per chunk, in sequence; map-reduce = one call per chunk + 1.")
    print("  - Details dropped: the more steps a method has (map, reduce, repeated refinements), the more detail can be lost.")


if __name__ == "__main__":
    main()
