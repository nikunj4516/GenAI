"""
PART 5 - Task 13: Build a Summarization Function (mini project: Document Summarizer)

    def summarize_document(text, method="map_reduce"):
        # returns summary

The function lives in summarizers.py (so that every task and your own code can import it):
    from summarizers import summarize_document
    summary = summarize_document(text, method="refine")        # "prompt" | "stuff" | "map_reduce" | "refine"

This script is a small command-line app around it.

Run:  python PART5_Mini_Project/task13_document_summarizer.py                       demo: all four methods on the report
      python PART5_Mini_Project/task13_document_summarizer.py --file my.txt --method refine
      python PART5_Mini_Project/task13_document_summarizer.py --text "Some long text ..." --method stuff
      cat notes.txt | python PART5_Mini_Project/task13_document_summarizer.py --file - --method map_reduce
"""

import argparse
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
from summarizers import summarize_document

SHORT_TEXT = ("The team met on Monday to plan the product launch. Marketing will prepare the campaign by the 10th, engineering "
              "will freeze the code on the 15th, and support will train on the new features in the last week. The budget of "
              "40,000 dollars was approved. The main risk is a delay in the payment system, which engineering will watch daily.")


def read_text(args):
    if args.text:
        return args.text
    if args.file == "-":
        return sys.stdin.read()
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            return f.read()
    return docs.load_text()


def demo(llm):
    text = docs.load_text()
    print(f"Document: {len(text):,} characters.  summarize_document(text, method) for every method:\n")
    for method in config.METHODS:
        result = summarizers.run_method(text, method, llm=llm)
        print(f"summarize_document(text, method='{method}')   [{result.llm_calls} LLM call(s), {result.seconds:.1f}s]")
        print("  " + result.summary.replace("\n", "\n  ") + "\n")

    print("A short text (a few sentences) works with every method; the chunked methods just have one chunk:")
    print(f"  {SHORT_TEXT[:90]}...")
    print("  map_reduce ->", summarizers.run_method(SHORT_TEXT, "map_reduce", llm=llm).summary.replace("\n", " ")[:200])

    print("\nInput checks (no LLM call is made):")
    for label, args in (("empty text", ("", "stuff")), ("unknown method", ("some text", "magic"))):
        try:
            summarize_document(*args)
        except ValueError as error:
            print(f"  {label:<15}-> ValueError: {error}")


def main():
    parser = argparse.ArgumentParser(description="Document summarizer: prompt | stuff | map_reduce | refine")
    parser.add_argument("--method", default="map_reduce", help="prompt, stuff, map_reduce or refine (default map_reduce)")
    parser.add_argument("--file", help="text file to summarize ('-' = read from standard input)")
    parser.add_argument("--text", help="text to summarize")
    args = parser.parse_args()

    print("=" * 70 + "\nTASK 13: DOCUMENT SUMMARIZER\n" + "=" * 70)
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")
    print(f"LLM: {models.provider_label()}")

    try:
        if not (args.file or args.text):
            return demo(llm)
        method = args.method.strip().lower().replace("-", "_")
        if method not in config.METHODS:
            models.fail(f"Unknown method '{args.method}'. Choose one of: {', '.join(config.METHODS)}")
        text = read_text(args)
        result = summarizers.run_method(text, method, llm=llm)
        print(f"\nInput: {len(text):,} characters   |   method: {method}   |   {result.chunks} chunk(s), {result.llm_calls} LLM call(s), {result.seconds:.1f}s")
        print("\nSUMMARY\n" + "-" * 70 + f"\n{result.summary}\n" + "-" * 70)
    except (FileNotFoundError, ValueError) as error:
        models.fail(str(error))
    except Exception as error:
        models.fail_llm(error)


if __name__ == "__main__":
    main()
