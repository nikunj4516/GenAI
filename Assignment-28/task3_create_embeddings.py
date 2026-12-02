"""Task 3: Create Embeddings.

Uses HuggingFace sentence-transformers embeddings (runs locally, no API key).
The first run downloads the model (about 90 MB).

Run:  python "PART 2 — Vector Store & Retriever/task3_create_embeddings.py"
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402
from app.vector_store import VectorStoreError, get_embeddings, split_documents  # noqa: E402


def cosine(a: list[float], b: list[float]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    print("=" * 70)
    print("TASK 3: Create Embeddings")
    print("=" * 70)
    print(f"Embedding model: {config.EMBEDDING_MODEL}")

    try:
        embeddings = get_embeddings()
        chunks = split_documents(load_documents())
    except (VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    texts = [c.page_content for c in chunks]
    vectors = embeddings.embed_documents(texts)
    print(f"\nChunks embedded : {len(vectors)}")
    print(f"Vector dimension: {len(vectors[0])}")
    print(f"First chunk     : {texts[0][:80]!r}...")
    print(f"First 6 values  : {[round(v, 4) for v in vectors[0][:6]]}")

    print("\n--- Semantic similarity check ---")
    query = embeddings.embed_query("Why do language models make up wrong facts?")
    ranked = sorted(range(len(texts)), key=lambda i: cosine(query, vectors[i]), reverse=True)
    print("Query: 'Why do language models make up wrong facts?'")
    for rank, i in enumerate(ranked[:3], start=1):
        print(f"  {rank}. similarity={cosine(query, vectors[i]):.3f} | {chunks[i].metadata['source']} | {texts[i][:70]!r}...")
    print("(Expect chunks about hallucination to rank first even though the words differ.)")

    print("\n[OK] Task 3 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
