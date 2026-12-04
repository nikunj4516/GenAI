"""
PART 1 - Task 2: Prompt-Based Summarization

  1. Create a PromptTemplate: a system instruction (role = summarizer) and a placeholder for the input text
  2. Pass the text to an LLM through LangChain  (prompt | llm | StrOutputParser)
  3. Generate and print the summary

The whole document goes into ONE prompt, so this only works while the text fits into the model's context window.

Run:  python PART1_Basic_Summarization/task2_prompt_based_summary.py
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
from langchain_core.output_parsers import StrOutputParser


def main():
    print("=" * 70)
    print("TASK 2: PROMPT-BASED SUMMARIZATION")
    print("=" * 70)
    try:
        text = docs.load_text()
        llm = models.get_llm()
    except FileNotFoundError as error:
        models.fail(str(error))
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    prompt = summarizers.prompt_basic()
    print(f"\nLLM: {models.provider_label()}")
    print(f"\nPromptTemplate  (input variables: {prompt.input_variables})")
    print("-" * 70)
    print(prompt.template)
    print("-" * 70)
    print(f"\nChain: prompt | llm | StrOutputParser     Input: {len(text):,} characters (~{metrics.tokens(text):,} tokens), sent in ONE call")

    try:
        result = summarizers.run_method(text, "prompt", llm=llm)
    except Exception as error:
        models.fail_llm(error)

    print(f"\nSUMMARY  ({metrics.words(result.summary)} words, {result.seconds:.1f}s, {result.llm_calls} LLM call)")
    print("-" * 70)
    print(result.summary)
    print("-" * 70)
    ratio = len(text) / max(len(result.summary), 1)
    print(f"Compression: {len(text):,} characters -> {len(result.summary):,} characters (about {ratio:.0f}x shorter)")
    titles = docs.key_titles()
    if titles:
        got = metrics.covered_titles(result.summary, titles)
        print(f"Coverage check: the summary mentions {len(got)} of the {len(titles)} highest-grossing movies of the report: {got}")
    print("\nTASK 2 COMPLETE. Read the summary yourself: is every statement in it really in the text?")


if __name__ == "__main__":
    main()
