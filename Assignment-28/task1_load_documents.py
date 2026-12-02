"""Task 1: Load Documents.

Loads the knowledge base with LangChain loaders:
  - TextLoader   for .txt files   (default: the files in data/)
  - PyPDFLoader  for .pdf files   (drop PDFs into data/)
  - CSVLoader    for product_reviews_dataset.csv (set DOC_SOURCE=csv in .env)
Prints the number of documents and sample content.

Run:  python "PART 1 — Document Ingestion for RAG/task1_load_documents.py"
"""
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 1: Load Documents")
    print("=" * 70)
    print(f"Document source: {config.DOC_SOURCE}"
          + (f"  (folder: {config.DATA_DIR})" if config.DOC_SOURCE == "files" else ""))

    try:
        documents = load_documents()
    except DocumentLoadError as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"\nNumber of documents loaded: {len(documents)}")
    per_source = Counter(doc.metadata["source"] for doc in documents)
    for source, count in per_source.items():
        print(f"  - {source}: {count} document(s)")
    total_chars = sum(len(doc.page_content) for doc in documents)
    print(f"Total characters: {total_chars:,}  (large enough to need chunking: "
          f"{'yes' if total_chars > config.CHUNK_SIZE else 'no'})")

    sample = documents[0]
    print("\n--- Sample content (first document, first 500 characters) ---")
    print(sample.page_content[:500])
    print("\n--- Sample metadata ---")
    print(sample.metadata)

    print("\n[OK] Task 1 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
