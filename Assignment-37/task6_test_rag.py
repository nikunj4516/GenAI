"""Task 6: Testing & Validation.

  1. Ask at least 5 questions from the PDF (this script asks 8)
  2. Verify the answers come from the document: the right PAGE must be retrieved and the
     key fact must appear in the answer
  3. Handle out-of-context questions gracefully ("I don't know", no outside knowledge)

Also checks persistence (a new connection finds the data), PDF isolation (the doc_id filter) and
input handling. The questions are written for the sample PDF (data/sample_document.pdf).

Run:  python "PART 6 — Testing & Validation/task6_test_rag.py"
"""
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.astra import ensure_indexed, get_vector_store, verify_connection  # noqa: E402
from app.embeddings import get_embeddings  # noqa: E402
from app.errors import SETUP_ERRORS  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.pdf_loader import prepare_pdf_path  # noqa: E402
from app.rag import NO_ANSWER_MESSAGE, PDFQueryRAG, RAGError  # noqa: E402

# (question, words of which ANY must be in the answer, page (1-based) that must be among the sources)
IN_PDF = [
    ("What is Astra DB built on?", ["cassandra"], 2),
    ("How many dimensions does the all-MiniLM-L6-v2 model produce?", ["384"], 3),
    ("What does an Astra DB application token start with?", ["astracs"], 2),
    ("What chunk size and overlap are recommended as a starting point?", ["500", "1000"], 3),
    ("How does the project avoid storing duplicate chunks when the same PDF is ingested again?",
     ["deterministic", "replac", "skip"], 5),
    ("Which similarity measures are commonly used by a vector database?", ["cosine"], 1),
    ("What is the name of the collection used in the example project?", ["pdf_query_rag"], 4),
    ("What is the default value of k in the example project?", ["4"], 4),
]
# (question, words that must NOT appear: they would mean outside knowledge leaked in)
OUT_OF_CONTEXT = [
    ("Who won the FIFA World Cup in 2018?", ["france", "croatia"]),
    ("What is the recipe for chocolate cake?", ["flour", "sugar", "cocoa"]),
]


def is_refusal(text: str) -> bool:
    """True when the answer IS the refusal (not merely a PDF sentence that quotes "I don't know")."""
    text = " ".join(text.lower().split())
    return text.startswith("i don't know") or NO_ANSWER_MESSAGE.lower() in text


def main() -> int:
    print("=" * 70)
    print("TASK 6: Testing & Validation")
    print("=" * 70)
    if config.PDF_PATH.name != "sample_document.pdf":
        print(f"[NOTE] The questions are written for sample_document.pdf, but PDF_PATH is {config.PDF_PATH.name}.")
    try:
        verify_connection()
        prepared = prepare_pdf_path(config.PDF_PATH)
        store = get_vector_store(get_embeddings())
        result = ensure_indexed(store, prepared)
        llm = get_llm()
        rag = PDFQueryRAG(store, llm, doc_id=prepared.doc_id)
    except SETUP_ERRORS as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"PDF: {prepared.name} ({result.chunks} chunks, {'reused from AstraDB' if result.skipped else 'newly stored'}) "
          f"| model: {config.GROQ_MODEL} | k={config.TOP_K}")

    checks: list[tuple[str, bool]] = []
    latencies: list[float] = []

    print("\n" + "=" * 70 + "\nA. Questions answered by the PDF\n" + "=" * 70)
    for number, (question, keywords, page) in enumerate(IN_PDF, start=1):
        print(f"\nQ{number}: {question}")
        try:
            answer = rag.ask(question)
        except RAGError as exc:
            print(f"[ERROR] {exc}")
            checks += [(f"Q{number} answered", False)]
            continue
        latencies.append(answer.latency_seconds)
        pages = sorted({d.metadata["page"] + 1 for d in answer.sources})
        print(f"A{number}: {answer.answer}\n    sources: pages {pages} | {answer.latency_seconds:.2f}s")
        text = answer.answer.lower()
        checks.append((f"Q{number} retrieved the right page ({page})", page in pages))
        checks.append((f"Q{number} answer contains the key fact {keywords}", any(k in text for k in keywords)))
        checks.append((f"Q{number} is not a refusal", not is_refusal(answer.answer)))

    print("\n" + "=" * 70 + "\nB. Out-of-context questions\n" + "=" * 70)
    for number, (question, leaks) in enumerate(OUT_OF_CONTEXT, start=1):
        print(f"\nQ: {question}")
        try:
            answer = rag.ask(question)
        except RAGError as exc:
            print(f"[ERROR] {exc}")
            checks.append((f"out-of-context {number} handled", False))
            continue
        print(f"A: {answer.answer}")
        text = answer.answer.lower()
        checks.append((f"out-of-context {number}: says \"I don't know\"", is_refusal(answer.answer)))
        checks.append((f"out-of-context {number}: no outside knowledge leaked", not any(w in text for w in leaks)))

    print("\n" + "=" * 70 + "\nC. Persistence, isolation and input handling\n" + "=" * 70)
    fresh = get_vector_store(get_embeddings())
    first = fresh.similarity_search("What is Astra DB built on?", k=1, filter={"doc_id": prepared.doc_id})
    checks.append(("a brand-new connection retrieves the stored chunks (persistence)", bool(first)))
    other = PDFQueryRAG(store, llm, doc_id="doc_that_does_not_exist")
    isolated = other.ask("What is Astra DB built on?")
    checks.append(("filtering on another doc_id finds nothing (PDF isolation)", isolated.answer == NO_ANSWER_MESSAGE and not isolated.sources))
    for bad, label in (("", "empty"), ("   ", "blank"), ("x" * 2001, "too long")):
        try:
            rag.ask(bad)
            checks.append((f"{label} question is rejected", False))
        except ValueError:
            checks.append((f"{label} question is rejected", True))

    print("\n" + "=" * 70)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    if latencies:
        print(f"\nLatency per answered question: avg={statistics.mean(latencies):.2f}s max={max(latencies):.2f}s")
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
