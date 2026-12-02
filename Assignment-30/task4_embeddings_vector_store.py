"""Task 4: Embeddings & Vector Store.

  1. Generate embeddings (HuggingFace sentence-transformers, runs locally)
  2. Store them in FAISS
  3. Create a retriever from the vector store

The first run downloads the embedding model (about 90 MB).

Run:  python "PART 2 — RAG Backend Pipeline/task4_embeddings_vector_store.py"
"""
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.vectorstores import FAISS  # noqa: E402

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402
from app.vector_store import (  # noqa: E402
    VectorStoreError,
    build_vector_store,
    get_embeddings,
    get_retriever,
    split_documents,
)

QUERIES = [
    "What is an LPU?",
    "Why does Streamlit need session state?",
    "How do I stop a chatbot from hallucinating?",
]


def main() -> int:
    print("=" * 70)
    print("TASK 4: Embeddings & Vector Store (FAISS)")
    print("=" * 70)
    try:
        embeddings = get_embeddings()
        chunks = split_documents(load_documents())
    except (VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"Embedding model: {config.EMBEDDING_MODEL}")
    sample_vector = embeddings.embed_query(chunks[0].page_content)
    print(f"Vector dimension: {len(sample_vector)}")

    started = time.perf_counter()
    try:
        store = build_vector_store(chunks, embeddings)
    except VectorStoreError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"Embedded and indexed {store.index.ntotal} chunks in {time.perf_counter() - started:.1f}s")

    retriever = get_retriever(store)
    print(f"Retriever: similarity search, k={config.TOP_K}")
    for query in QUERIES:
        started = time.perf_counter()
        results = retriever.invoke(query)
        print(f"\nQuery: {query}  ({(time.perf_counter() - started) * 1000:.0f} ms)")
        for rank, doc in enumerate(results, start=1):
            print(f"  {rank}. [{doc.metadata['source']}] {' '.join(doc.page_content.split())[:100]}...")

    print("\n--- Save and reload the index ---")
    with tempfile.TemporaryDirectory() as tmp:
        store.save_local(tmp)
        reloaded = FAISS.load_local(tmp, embeddings, allow_dangerous_deserialization=True)  # our own file
        same = reloaded.similarity_search(QUERIES[0], k=1)[0].page_content == store.similarity_search(QUERIES[0], k=1)[0].page_content
        print(f"Reloaded index has {reloaded.index.ntotal} vectors; same top result: {same}")

    print("\n[OK] Task 4 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
