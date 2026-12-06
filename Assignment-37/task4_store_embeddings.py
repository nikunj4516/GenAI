"""Task 4: Store Embeddings in AstraDB.

  1. Embedding model        HuggingFace all-MiniLM-L6-v2 (384 dimensions, runs locally)
  2. Store the embeddings   AstraDBVectorStore (collection is created automatically)
  3. Verify persistence     a brand-new connection must find the stored chunks

Run:  python "PART 4 — Store Embeddings in AstraDB/task4_store_embeddings.py" [path/to/file.pdf]
Options:  --force            re-embed and replace this PDF's chunks
          --delete           delete this PDF's chunks from AstraDB and exit
          --drop-collection  delete the WHOLE collection (asks for confirmation) and exit
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.astra import (  # noqa: E402
    count_chunks,
    delete_document,
    drop_collection,
    ensure_indexed,
    get_vector_store,
    verify_connection,
)
from app.embeddings import get_embeddings  # noqa: E402
from app.errors import SETUP_ERRORS  # noqa: E402
from app.pdf_loader import prepare_pdf_path  # noqa: E402

QUERY = "What is Astra DB built on?"


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    pdf_path = Path(args[0]) if args else config.PDF_PATH

    print("=" * 70)
    print("TASK 4: Store Embeddings in AstraDB")
    print("=" * 70)
    try:
        info = verify_connection()
        print(f"Connected to AstraDB | collection: {config.ASTRA_COLLECTION}")

        if "--drop-collection" in flags:
            answer = input(f"Type the collection name '{config.ASTRA_COLLECTION}' to delete it for good: ").strip()
            if answer != config.ASTRA_COLLECTION:
                print("Cancelled.")
                return 1
            drop_collection()
            print("Collection deleted.")
            return 0

        prepared = prepare_pdf_path(pdf_path)
        print(f"PDF: {prepared.name} | {prepared.pages} pages -> {len(prepared.chunks)} chunks | doc_id={prepared.doc_id}")

        embeddings = get_embeddings()
        dimension = len(embeddings.embed_query("dimension check"))
        print(f"Embedding model: {config.EMBEDDING_MODEL} ({dimension} dimensions)")
        store = get_vector_store(embeddings)

        if "--delete" in flags:
            print(f"Deleted {delete_document(store, prepared.doc_id)} chunk(s) of {prepared.name}.")
            return 0

        print("\n[1] Embedding and storing the chunks ...")
        result = ensure_indexed(store, prepared, force="--force" in flags)
        if result.skipped:
            print(f"    Already stored in AstraDB ({result.chunks} chunks): nothing to embed. ({result.seconds:.1f}s)")
        else:
            print(f"    Stored {result.chunks} chunks in {result.seconds:.1f}s")

        print("\n[2] Verifying persistence with a NEW connection ...")
        fresh_store = get_vector_store(get_embeddings())  # new objects, nothing shared in memory
        stored = count_chunks(prepared.doc_id)
        total = count_chunks()
        hits = fresh_store.similarity_search_with_score(QUERY, k=3, filter={"doc_id": prepared.doc_id})
        print(f"    chunks stored for this PDF: {stored} | total in collection: {total}")
        print(f"    query: {QUERY!r}")
        for rank, (doc, score) in enumerate(hits, start=1):
            print(f"      {rank}. score={score:.3f} | page {doc.metadata['page'] + 1} | "
                  f"{' '.join(doc.page_content.split())[:90]}...")

        print("\n[3] Re-running the ingestion must not create duplicates ...")
        again = ensure_indexed(store, prepared)
        count_after = count_chunks(prepared.doc_id)

        checks = {
            "all chunks were stored": stored == len(prepared.chunks),
            "a fresh connection finds the data (persistence)": len(hits) > 0,
            "search results come from this PDF": all(d.metadata.get("doc_id") == prepared.doc_id for d, _ in hits),
            "the best match is on page 2 (Astra DB section)": bool(hits) and hits[0][0].metadata["page"] + 1 == 2
            if prepared.name == "sample_document.pdf" else True,
            "re-ingestion skipped, no duplicates": again.skipped and count_after == stored,
        }
    except SETUP_ERRORS as exc:
        print(f"[FAIL] {exc}")
        return 1

    print("\n" + "=" * 70)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
