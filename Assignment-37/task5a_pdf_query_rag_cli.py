"""Task 5 (command line): PDF Query RAG application.

    PDF -> Splitter -> Embeddings -> AstraDB -> Retriever -> LLM -> Answer

  1. Accepts user questions
  2. Retrieves the relevant PDF chunks from AstraDB
  3. Generates grounded answers (and says "I don't know" when the PDF has no answer)

Run:  python "PART 5 — PDF Query RAG Application/task5a_pdf_query_rag_cli.py" [path/to/file.pdf]
Ask one question and exit:  ... --question "What is Astra DB built on?"
Commands in the chat: /sources  /help  /exit
"""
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
from app.rag import PDFQueryRAG, RAGAnswer, RAGError  # noqa: E402

HELP = "Commands: /sources (show the chunks used for the last answer)  /help  /exit"


def show_sources(answer: RAGAnswer | None) -> None:
    if answer is None or not answer.sources:
        print("No sources for the last answer.")
        return
    for rank, doc in enumerate(answer.sources, start=1):
        print(f"  [{rank}] page {doc.metadata['page'] + 1}: {' '.join(doc.page_content.split())[:150]}...")


def ask(rag: PDFQueryRAG, question: str) -> RAGAnswer | None:
    try:
        answer = rag.ask(question)
    except ValueError as exc:
        print(f"[Input] {exc}")
        return None
    except RAGError as exc:
        print(f"[Error] {exc}")
        return None
    print(f"\nAnswer: {answer.answer}")
    pages = sorted({d.metadata["page"] + 1 for d in answer.sources})
    print(f"(pages used: {pages or 'none'} | {answer.latency_seconds:.1f}s)")
    return answer


def main() -> int:
    argv = sys.argv[1:]
    question = None
    if "--question" in argv:
        index = argv.index("--question")
        question = " ".join(argv[index + 1:]).strip() or None
        argv = argv[:index]
    pdf_path = Path(argv[0]) if argv else config.PDF_PATH

    print("=" * 70)
    print("TASK 5: PDF Query RAG (AstraDB + LangChain + Groq)")
    print("=" * 70)
    try:
        verify_connection()
        prepared = prepare_pdf_path(pdf_path)
        store = get_vector_store(get_embeddings())
        result = ensure_indexed(store, prepared)
        rag = PDFQueryRAG(store, get_llm(), doc_id=prepared.doc_id)
    except SETUP_ERRORS as exc:
        print(f"[FAIL] {exc}")
        return 1

    state = "already stored in AstraDB, reused" if result.skipped else "embedded and stored in AstraDB"
    print(f"PDF: {prepared.name} ({prepared.pages} pages, {result.chunks} chunks): {state}")
    print(f"Collection: {config.ASTRA_COLLECTION} | model: {config.GROQ_MODEL} | top-k: {config.TOP_K}")

    if question:
        return 0 if ask(rag, question) else 1

    print(HELP)
    last: RAGAnswer | None = None
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not text:
            continue
        command = text.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            print("Bye!")
            return 0
        if command == "/help":
            print(HELP)
        elif command == "/sources":
            show_sources(last)
        elif command.startswith("/"):
            print(f"Unknown command. {HELP}")
        else:
            last = ask(rag, text) or last


if __name__ == "__main__":
    sys.exit(main())
