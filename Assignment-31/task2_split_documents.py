"""
PART 1 - Task 2: Text Splitting

  1. Use RecursiveCharacterTextSplitter
  2. Configure chunk_size (1200) and chunk_overlap (150)
  3. Split the PDF content into chunks, print the number of chunks, their sizes and sample chunks

The splitter cuts at blank lines first, then lines, then sentences. Every movie entry is preceded by a blank line,
so a chunk is normally one complete movie entry. Every chunk gets metadata: file, page, movie titles and a readable label,
which the chatbot later shows as the source of an answer.

No LLM is needed.   Run:  python PART1_PDF_Ingestion/task2_split_documents.py
"""

import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import ingestion


def main():
    print("=" * 70)
    print("TASK 2: SPLIT DOCUMENTS INTO CHUNKS")
    print("=" * 70)
    try:
        pages = ingestion.load_pdfs()
    except (FileNotFoundError, ValueError) as error:
        print(f"\n{error}")
        sys.exit(1)
    chunks = ingestion.split_documents(pages)
    sizes = [len(c.page_content) for c in chunks]

    print(f"\nSplitter : RecursiveCharacterTextSplitter(chunk_size={config.CHUNK_SIZE}, chunk_overlap={config.CHUNK_OVERLAP})")
    print(f"PDF pages: {len(pages)}   ->   chunks: {len(chunks)}")
    print(f"Chunk size (characters): min {min(sizes)}, average {round(statistics.mean(sizes))}, max {max(sizes)}")
    over = sum(1 for s in sizes if s > config.CHUNK_SIZE)
    print(f"Chunks longer than the limit: {over}  (only the label line added to a continued chunk can exceed it)")

    print("\nChunks per file:")
    for path in ingestion.pdf_paths():
        name = os.path.basename(path)
        print(f"  {name:<30}{sum(1 for c in chunks if c.metadata['file'] == name):>5} chunks")

    print("\nSample chunk #1 (a complete movie entry):")
    sample = chunks[3]
    print(f"  metadata: {{'file': {sample.metadata['file']!r}, 'page': {sample.metadata['page_number']}, 'titles': {sample.metadata['titles']}, 'chunk_id': {sample.metadata['chunk_id']!r}}}")
    print(f"  label   : {sample.metadata['label']}")
    print("  " + sample.page_content[:420].replace("\n", "\n  ") + ("\n  ..." if len(sample.page_content) > 420 else ""))

    continued = [c for c in chunks if "(continued)" in c.page_content[:80]]
    if continued:
        c = continued[0]
        print(f"\nSample chunk #2 (a long entry that was cut: the chunk starts with a label line, {len(continued)} such chunks):")
        print("  " + c.page_content[:260].replace("\n", "\n  ") + "\n  ...")

    shared = sum(1 for a, b in zip(chunks, chunks[1:])
                 if a.metadata["source"] == b.metadata["source"] and a.page_content[-60:-10] in b.page_content)
    print(f"\nNeighbouring chunks that share text (overlap): {shared}. Overlap is only used when an entry has to be cut in the middle;")
    print("complete entries are separated at blank lines and do not need it.")
    print("Next: Tasks 3 and 4 turn the chunks into embeddings and store them in FAISS.")


if __name__ == "__main__":
    main()
