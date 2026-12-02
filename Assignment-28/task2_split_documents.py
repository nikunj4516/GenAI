"""Task 2: Split Documents into Chunks.

(The assignment skips the number 2: chunking is required before embeddings,
 and the dataset note says documents must be large enough to need it.)

Uses LangChain's RecursiveCharacterTextSplitter (chunk_size / chunk_overlap from config).

Run:  python "PART 1 — Document Ingestion for RAG/task2_split_documents.py"
"""
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402
from app.vector_store import split_documents  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 2: Split Documents into Chunks")
    print("=" * 70)
    try:
        documents = load_documents()
    except DocumentLoadError as exc:
        print(f"[FAIL] {exc}")
        return 1

    chunks = split_documents(documents)
    sizes = [len(c.page_content) for c in chunks]
    print(f"chunk_size={config.CHUNK_SIZE} | chunk_overlap={config.CHUNK_OVERLAP}")
    print(f"Documents: {len(documents)}  ->  Chunks: {len(chunks)}")
    print(f"Chunk length (chars): min={min(sizes)} | avg={statistics.mean(sizes):.0f} | max={max(sizes)}")

    middle = chunks[len(chunks) // 2]
    print("\n--- Sample chunk ---")
    print(middle.page_content)
    print(f"\nMetadata: {middle.metadata}")

    print("\n--- Overlap demonstration (end of chunk 1 vs start of chunk 2, same document) ---")
    for first, second in zip(chunks, chunks[1:]):
        if first.metadata["source"] == second.metadata["source"] and first.metadata.get("start_index") is not None:
            print(f"Chunk A ends  : ...{first.page_content[-80:]!r}")
            print(f"Chunk B starts: {second.page_content[:80]!r}...")
            break

    print("\n[OK] Task 2 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
