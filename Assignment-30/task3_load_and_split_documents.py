"""Task 3: Document Loading & Text Splitting.

  1. Load documents with LangChain loaders (TextLoader for .txt, PyPDFLoader for .pdf)
  2. Split with RecursiveCharacterTextSplitter
  3. Configure chunk_size and chunk_overlap

Run:  python "PART 2 — RAG Backend Pipeline/task3_load_and_split_documents.py"
"""
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402
from app.vector_store import split_documents  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 3: Document Loading & Text Splitting")
    print("=" * 70)
    try:
        documents = load_documents()
    except DocumentLoadError as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"Documents loaded: {len(documents)}")
    for source, count in Counter(d.metadata["source"] for d in documents).items():
        print(f"  - {source}: {count} document(s)")
    total = sum(len(d.page_content) for d in documents)
    print(f"Total characters: {total:,} (needs chunking: {'yes' if total > config.CHUNK_SIZE else 'no'})")

    chunks = split_documents(documents)
    sizes = [len(c.page_content) for c in chunks]
    print(f"\nConfigured: chunk_size={config.CHUNK_SIZE} | chunk_overlap={config.CHUNK_OVERLAP}")
    print(f"Chunks: {len(chunks)} | length min={min(sizes)} avg={statistics.mean(sizes):.0f} max={max(sizes)}")
    print(f"\n--- Sample chunk ---\n{chunks[len(chunks) // 2].page_content}")
    print(f"Metadata: {chunks[len(chunks) // 2].metadata}")

    print("\n--- Effect of chunk_size / chunk_overlap ---")
    print(f"{'chunk_size':>10} {'overlap':>8} {'chunks':>7} {'avg length':>11}")
    for size, overlap in [(300, 50), (500, 80), (700, 100), (1000, 150), (1500, 200)]:
        trial = split_documents(documents, chunk_size=size, chunk_overlap=overlap)
        avg = statistics.mean(len(c.page_content) for c in trial)
        marker = "  <- configured" if (size, overlap) == (config.CHUNK_SIZE, config.CHUNK_OVERLAP) else ""
        print(f"{size:>10} {overlap:>8} {len(trial):>7} {avg:>11.0f}{marker}")
    print("Smaller chunks = more precise matches but less context; larger chunks = more context but more noise.")

    print("\n[OK] Task 3 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
