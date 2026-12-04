"""
PART 1 - Task 1: Load and Prepare Text

  1. Load the document with a LangChain document loader (TextLoader)
  2. Print the total number of characters and a sample preview

The document is a report of about 16,000 characters (4-5 pages) on 30 Science Fiction movies, written by prepare_data.py
from data/Movie_recommendation.csv. It is far longer than the 3,000 characters the assignment asks for, so it needs chunking
in the map-reduce and refine tasks.

No LLM needed.   Run:  python PART1_Basic_Summarization/task1_load_prepare_text.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import docs
import metrics


def main():
    print("=" * 70)
    print("TASK 1: LOAD AND PREPARE TEXT")
    print("=" * 70)
    try:
        documents = docs.load_documents()
    except FileNotFoundError as error:
        print(f"\n{error}")
        sys.exit(1)
    text = docs.load_text()

    print(f"\nLoader          : langchain_community.document_loaders.TextLoader")
    print(f"Source          : {os.path.relpath(config.DOCUMENT_FILE, config.ROOT)}  (made from {os.path.basename(config.CSV_FILE)})")
    print(f"Documents loaded: {len(documents)}")
    print(f"Total characters: {len(text):,}")
    print(f"Words           : {metrics.words(text):,}")
    print(f"Lines           : {len(text.splitlines()):,}")
    print(f"About {len(text) // 3000} pages of text, roughly {metrics.tokens(text):,} tokens")

    print("\nSample content (first 800 characters):")
    print("-" * 70)
    print(text[:800] + " ...")
    print("-" * 70)

    chunks = docs.split_text(text)
    print(f"\nWith chunk_size={config.CHUNK_SIZE} and overlap={config.CHUNK_OVERLAP} the text becomes {len(chunks)} chunks "
          f"(sizes: {[len(c.page_content) for c in chunks]}).")
    ok = len(text) >= 3000
    print(f"\n{'PASS' if ok else 'FAIL'}: the document has {len(text):,} characters (the assignment asks for at least 3,000).")
    print("Next: Task 2 summarizes it with a prompt.")


if __name__ == "__main__":
    main()
