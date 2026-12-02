"""Task 4: Store Embeddings in a Vector Store (FAISS) and Create a Retriever.

Builds the FAISS index (or loads the saved one from vectorstore/), then queries it
through a LangChain retriever.

Run:  python "PART 2 — Vector Store & Retriever/task4_vector_store_retriever.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError  # noqa: E402
from app.vector_store import (  # noqa: E402
    VectorStoreError,
    get_embeddings,
    get_retriever,
    load_or_build_vector_store,
)

QUERIES = [
    "What is chunk overlap and why is it useful?",
    "What does MessagesPlaceholder do?",
    "How does FAISS differ from ChromaDB?",
]


def main() -> int:
    print("=" * 70)
    print("TASK 4: FAISS Vector Store + Retriever")
    print("=" * 70)
    try:
        embeddings = get_embeddings()
        store = load_or_build_vector_store(embeddings)
    except (VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"Vectors in FAISS index: {store.index.ntotal}")
    print(f"Saved to              : {config.VECTORSTORE_DIR}")
    retriever = get_retriever(store)
    print(f"Retriever             : similarity search, k={config.TOP_K}")

    for query in QUERIES:
        print("\n" + "-" * 70)
        print(f"Query: {query}")
        for rank, doc in enumerate(retriever.invoke(query), start=1):
            preview = " ".join(doc.page_content.split())[:110]
            print(f"  {rank}. [{doc.metadata['source']}] {preview}...")

    print("\n--- Distance scores for the first query (lower = closer) ---")
    for doc, score in store.similarity_search_with_score(QUERIES[0], k=3):
        print(f"  score={score:.3f} | {doc.metadata['source']}")

    print("\n[OK] Task 4 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
