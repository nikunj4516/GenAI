"""
PART 2 - Task 6: Comparison with the Prompt-Based Summary

Compares the prompt-only summary (Task 2) with the stuff-chain summary (Task 5):
  * output quality   (the same prompt is used, so the two summaries should be about equally good; they will not be
                      word-for-word identical, because an LLM can word the same content differently every time)
  * limitations      (both put the WHOLE text into ONE prompt: the context window is the limit. The second part
                      computes, without any LLM, which windows this document and bigger ones would fit into)

Run:  python PART2_Stuff_Chain/task6_compare_prompt_vs_stuff.py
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

WINDOWS = [("4k window", 4096), ("8k window", 8192), ("32k window", 32768), ("128k window", 128000)]
DOCUMENTS = [("this report (16 thousand characters)", None), ("a 50-page report", 50 * 3000), ("a 300-page book", 300 * 3000)]


def main():
    print("=" * 70)
    print("TASK 6: PROMPT-ONLY vs STUFF CHAIN")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")
    print(f"\nLLM: {models.provider_label()}   |   input: {len(text):,} characters")

    try:
        prompt_result = summarizers.run_method(text, "prompt", llm=llm)
        stuff_result = summarizers.run_method(text, "stuff", llm=llm)
    except Exception as error:
        models.fail_llm(error)

    titles = docs.key_titles()
    for result, name in ((prompt_result, "PROMPT-ONLY SUMMARY"), (stuff_result, "STUFF CHAIN SUMMARY")):
        print(f"\n{name}\n" + "-" * 70 + f"\n{result.summary}\n" + "-" * 70)

    print("\nCOMPARISON")
    print(f"  {'':<20}{'words':>8}{'seconds':>9}{'LLM calls':>11}{'key titles':>12}")
    for name, r in (("prompt-only", prompt_result), ("stuff chain", stuff_result)):
        got = f"{len(metrics.covered_titles(r.summary, titles))}/{len(titles)}" if titles else "-"
        print(f"  {name:<20}{metrics.words(r.summary):>8}{r.seconds:>9.1f}{r.llm_calls:>11}{got:>12}")

    print("\nDIFFERENCES IN OUTPUT QUALITY")
    print("  Both methods send the same prompt with the same text in one call, so the quality is expected to be")
    print("  about the same; differences you see above are normal wording differences between two LLM runs.")
    print("  What the stuff chain adds is NOT better content but a standard interface: it takes LangChain Documents,")
    print("  and 'map_reduce' / 'refine' can be used by changing one argument (Tasks 8 and 11).")

    print("\nLIMITATIONS (shared by both) - estimated size of the prompt vs the context window, no LLM needed")
    overhead = metrics.tokens(summarizers.SYSTEM) + 300             # instructions + room for the summary
    print(f"  {'document':<40}{'~tokens':>10}   " + "   ".join(f"{name:<11}" for name, _ in WINDOWS))
    for name, characters in DOCUMENTS:
        size = (metrics.tokens(text) if characters is None else characters // 4) + overhead
        fits = "   ".join(f"{'fits' if size <= window else 'TOO LONG':<11}" for _, window in WINDOWS)
        print(f"  {name:<40}{size:>10,}   {fits}")
    print("\n  The window is the model's limit for prompt + answer, in tokens (about 4 characters each). Typical sizes: small local models")
    print("  4k-8k (Ollama's own default is even smaller unless num_ctx is raised), mid-size models about 32k, large cloud models 128k or more.")
    print("  A document that does not fit cannot be summarized in one call: it is rejected by the API, or (for example in")
    print("  Ollama with a too small num_ctx) silently cut. Then the text must be split: map_reduce (Task 8) or refine (Task 11).")
    print("  Even a document that fits costs one big prompt every time, and very long prompts can make a model overlook details.")


if __name__ == "__main__":
    main()
