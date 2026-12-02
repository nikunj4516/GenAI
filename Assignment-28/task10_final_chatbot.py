"""Task 10: Final Conversational RAG Assistant (command line).

  * Performs document retrieval (FAISS)
  * Maintains conversation history (trimmed)
  * Answers follow-up questions correctly
  * Answers only from the documents ("I don't know" otherwise)

Commands:  /history  show remembered messages   /sources  show sources of the last answer
           /reset    forget the conversation    /help     show commands     /exit  quit

Run:  python "PART 6 — Mini Project Conversational RAG Assistant/task10_final_chatbot.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.rag_chain import AssistantError, RAGResponse, create_assistant  # noqa: E402
from app.vector_store import VectorStoreError  # noqa: E402

HELP = "Commands: /history  /sources  /reset  /help  /exit"


def print_sources(response: RAGResponse | None) -> None:
    if response is None:
        print("No answer yet.")
        return
    for rank, doc in enumerate(response.sources, start=1):
        page = doc.metadata.get("page")
        where = f"{doc.metadata['source']}" + (f", page {page + 1}" if isinstance(page, int) else "")
        print(f"  [{rank}] {where}: {' '.join(doc.page_content.split())[:120]}...")


def main() -> int:
    print("=" * 70)
    print("Conversational RAG Assistant (Groq + LangChain + FAISS)")
    print("=" * 70)
    try:
        bot = create_assistant()
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    mode = (f"last {config.MAX_HISTORY_MESSAGES} messages" if config.HISTORY_TRIM_MODE == "messages"
            else f"~{config.MAX_HISTORY_TOKENS} tokens")
    print(f"Model: {config.GROQ_MODEL} | memory: {mode} | follow-up rewriting: {config.CONDENSE_QUESTIONS}")
    print(HELP)

    last: RAGResponse | None = None
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not question:
            continue
        command = question.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            print("Bye!")
            return 0
        if command == "/help":
            print(HELP)
        elif command == "/reset":
            bot.reset()
            last = None
            print("Conversation cleared.")
        elif command == "/history":
            history = bot.session.get_history()
            if not history:
                print("(history is empty)")
            for message in history:
                print(f"  [{'You' if message.type == 'human' else 'Bot'}] {' '.join(str(message.content).split())[:140]}")
        elif command == "/sources":
            print_sources(last)
        elif command.startswith("/"):
            print(f"Unknown command. {HELP}")
        else:
            try:
                last = bot.ask(question)
            except ValueError as exc:
                print(f"[Input error] {exc}")
                continue
            except AssistantError as exc:
                print(f"[Error] {exc}")
                continue
            print(f"\nBot: {last.answer}")
            files = sorted({d.metadata['source'] for d in last.sources})
            print(f"     (sources: {', '.join(files)} | {last.latency_seconds:.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
