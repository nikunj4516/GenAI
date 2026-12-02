"""
PART 2 - Task 3: Create Embeddings

  1. Use an embedding model (OpenAI or Ollama, chosen with LLM_PROVIDER in .env)
  2. Generate embeddings for PDF chunks

An embedding is a list of numbers that represents the MEANING of a text. Texts with similar meaning get vectors that
point in a similar direction, which is measured with cosine similarity. This task embeds a sample of chunks and a
question and shows that the chunk that answers the question is the most similar one.
(Task 4 embeds ALL chunks and stores them in FAISS.)

Needs:  an embedding model (OpenAI key or Ollama), see .env.example
Run:    python PART2_Embeddings_Vector_Store/task3_create_embeddings.py
"""

import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import ingestion
import models


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main():
    print("=" * 70)
    print("TASK 3: CREATE EMBEDDINGS")
    print("=" * 70)
    try:
        embeddings = models.get_embeddings()
    except models.ModelNotConfigured as error:
        models.fail(f"No embedding model available.\n{error}")

    chunks = ingestion.split_documents(ingestion.load_pdfs())
    wanted = ["Avatar", "Titanic", "Toy Story", "The Dark Knight Rises", "Jurassic World", "Frozen"]
    sample = []
    for title in wanted:
        match = next((c for c in chunks if c.metadata["titles"][:1] == [title]), None)
        if match is not None:
            sample.append(match)
    print(f"\nEmbedding model : {models.embedding_name()}  (provider: {config.LLM_PROVIDER})")
    print(f"All chunks      : {len(chunks)}   |   sample embedded here: {len(sample)} chunks")

    try:
        start = time.perf_counter()
        vectors = embeddings.embed_documents([c.page_content for c in sample])      # one vector per chunk
        elapsed = time.perf_counter() - start
        question = config.RETRIEVAL_QUERIES[0][0]
        query_vector = embeddings.embed_query(question)                              # the question gets a vector too
    except Exception as error:
        models.fail_llm(error)

    print(f"\n[1] Embedding the sample took {elapsed:.1f} s")
    print(f"    vectors: {len(vectors)}   dimension of each vector: {len(vectors[0])}")
    print(f"    first 6 numbers of the first vector ({sample[0].metadata['titles'][0]}): "
          f"{[round(x, 4) for x in vectors[0][:6]]}")
    norm = math.sqrt(sum(x * x for x in vectors[0]))
    print(f"    length of the vector: {norm:.3f}  (many embedding models return vectors of length 1)")

    print(f"\n[2] Which chunk is closest to the question?\n    Q: {question}")
    scores = sorted(((cosine(query_vector, v), c.metadata["titles"][0]) for v, c in zip(vectors, sample)), reverse=True)
    for score, title in scores:
        print(f"    cosine similarity {score:.3f}   {title}")
    best = scores[0][1]
    print(f"\n    Closest chunk: {best}  ->  {'PASS: it is the movie the question describes' if best == 'Avatar' else 'CHECK: expected Avatar'}")
    print("Next: Task 4 embeds every chunk and stores the vectors in a FAISS vector store.")


if __name__ == "__main__":
    main()
