"""
PART 2 - Task 4: Store Embeddings in a Vector Store and Create a Retriever

  1. Store the embeddings in FAISS
  2. Create a retriever from the vector store

    chunks -> embedding model -> vectors -> FAISS index (saved in vectorstores/)  ->  retriever(question) -> top-k chunks

The store is saved on disk, so the (paid) embedding step only runs once; it is rebuilt automatically when the
PDFs, the embedding model or the chunk settings change.

Needs:  an embedding model (OpenAI key or Ollama), see .env.example
Run:    python PART2_Embeddings_Vector_Store/task4_vectorstore_retriever.py
        python PART2_Embeddings_Vector_Store/task4_vectorstore_retriever.py --rebuild
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.vectorstores import FAISS

import ingestion
import models


def main():
    parser = argparse.ArgumentParser(description="FAISS vector store and retriever")
    parser.add_argument("--rebuild", action="store_true", help="embed all chunks again")
    args = parser.parse_args()

    print("=" * 70)
    print("TASK 4: VECTOR STORE (FAISS) AND RETRIEVER")
    print("=" * 70)
    try:
        store = ingestion.get_vectorstore(rebuild=args.rebuild)
    except models.ModelNotConfigured as error:
        models.fail(f"No embedding model available.\n{error}")
    except Exception as error:
        models.fail_llm(error)

    print(f"\nFAISS index: {store.index.ntotal} vectors of dimension {store.index.d}")
    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": config.RETRIEVER_K})
    print(f"Retriever  : store.as_retriever(search_type='similarity', k={config.RETRIEVER_K})  ->  type {type(retriever).__name__}")

    passed = 0
    try:
        for question, expected in config.RETRIEVAL_QUERIES:
            print(f"\nQuestion: {question}")
            results = store.similarity_search_with_score(question, k=config.RETRIEVER_K)
            for rank, (doc, distance) in enumerate(results, start=1):
                print(f"   {rank}. {doc.metadata['label']:<55} distance {distance:.3f}  (smaller = closer)")
            docs = retriever.invoke(question)
            hit = any(expected.lower() in " ".join(d.metadata["titles"]).lower() for d in docs)
            passed += hit
            print(f"   retriever.invoke() returned {len(docs)} chunks; expected '{expected}' among them: {'PASS' if hit else 'FAIL'}")

        # the saved store gives the same answers after loading it again
        reloaded = FAISS.load_local(ingestion._store_folder(), models.get_embeddings(), allow_dangerous_deserialization=True)
        same = [d.metadata["chunk_id"] for d in reloaded.similarity_search(config.RETRIEVAL_QUERIES[0][0], k=3)] == \
               [d.metadata["chunk_id"] for d in store.similarity_search(config.RETRIEVAL_QUERIES[0][0], k=3)]
    except Exception as error:
        models.fail_llm(error)

    print("\n" + "=" * 70)
    print(f"SUMMARY: the right movie was retrieved for {passed} / {len(config.RETRIEVAL_QUERIES)} questions")
    print(f"         store loaded again from disk gives identical results: {same}")
    print("=" * 70)


if __name__ == "__main__":
    main()
