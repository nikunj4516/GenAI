"""
PART 1 - Task 1: Load PDF Documents

  1. Use a LangChain PDF loader (PyPDFLoader) to load the PDFs
  2. Print the number of pages and a sample page

The PDFs are 8 movie guides (data/pdfs/*.pdf), one per genre, written from data/Movie_recommendation.csv by
prepare_data.py. Together they have about 100 pages and 300,000 characters: far too much for one prompt, so they must be
chunked (Task 2) and searched (Tasks 3-4). Any other text PDF that you put into data/pdfs/ is loaded the same way.

PyPDFLoader returns ONE Document per PAGE; its metadata holds the file and the page number.
No LLM is needed.   Run:  python PART1_PDF_Ingestion/task1_load_pdf_documents.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import ingestion


def main():
    print("=" * 70)
    print("TASK 1: LOAD PDF DOCUMENTS")
    print("=" * 70)
    try:
        pages = ingestion.load_pdfs()
    except (FileNotFoundError, ValueError) as error:
        print(f"\n{error}")
        sys.exit(1)

    paths = ingestion.pdf_paths()
    print(f"\nLoader        : langchain_community.document_loaders.PyPDFLoader (one call per PDF)")
    print(f"Folder        : {os.path.relpath(config.DOCS_DIR, config.ROOT)}")
    print(f"Number of PDFs : {len(paths)}")
    print(f"Number of pages: {len(pages)}")
    total = sum(len(p.page_content) for p in pages)
    print(f"Total characters: {total:,}  (about {total // 4:,} tokens: too long for a single prompt)\n")

    print(f"  {'#':<3}{'PDF file':<30}{'pages':>7}{'characters':>13}")
    for i, path in enumerate(paths, start=1):
        mine = [p for p in pages if p.metadata["source"] == path]
        print(f"  {i:<3}{os.path.basename(path):<30}{len(mine):>7}{sum(len(p.page_content) for p in mine):>13,}")

    sample = pages[1]
    print(f"\nSample page: page {sample.metadata['page'] + 1} of {os.path.basename(sample.metadata['source'])}")
    print(f"  metadata : {{'source': {os.path.basename(sample.metadata['source'])!r}, 'page': {sample.metadata['page']}, 'total_pages': {sample.metadata.get('total_pages')}}}")
    print("  content (first 700 characters):")
    print("  " + sample.page_content[:700].replace("\n", "\n  ") + "\n  ...")

    print("\nCleaning applied after loading: trailing spaces removed and a blank line placed before each 'Title:' line,")
    print("so the splitter (Task 2) prefers to cut between movie entries. Empty pages (scans without text) are skipped.")
    print("Next: Task 2 splits the pages into chunks.")


if __name__ == "__main__":
    main()
