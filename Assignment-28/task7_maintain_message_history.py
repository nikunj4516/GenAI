"""Task 7: Maintain Message History.

  1. Store the user and AI messages after each interaction
  2. Pass the history to the prompt through MessagesPlaceholder

Run:  python "PART 4 — Q&A RAG Chain with Message History/task7_maintain_message_history.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.document_loader import DocumentLoadError  # noqa: E402
from app.history import ChatSession  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.rag_chain import AssistantError, ConversationalRAG, build_components  # noqa: E402
from app.vector_store import VectorStoreError  # noqa: E402

TURNS = [
    "What is Retrieval-Augmented Generation?",
    "Explain more about its limitations.",
    "And what are its benefits?",
]


def show_history(session: ChatSession) -> None:
    print(f"   Stored history ({len(session)} messages):")
    for message in session.get_history():
        role = "HUMAN" if message.type == "human" else "AI   "
        preview = " ".join(str(message.content).split())[:90]
        print(f"     [{role}] {preview}")


def main() -> int:
    print("=" * 70)
    print("TASK 7: Maintain Message History")
    print("=" * 70)
    try:
        retriever, llm, _ = build_components()
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    session = ChatSession(session_id="task7", max_messages=20)  # large limit: no trimming here
    bot = ConversationalRAG(retriever, llm, session=session)
    checks = []

    for turn, question in enumerate(TURNS, start=1):
        print(f"\n--- Turn {turn} ---\nUser : {question}")
        try:
            response = bot.ask(question)
        except AssistantError as exc:
            print(f"[ERROR] {exc}")
            return 1
        if response.standalone_question != question:
            print(f"(Rewritten for retrieval: {response.standalone_question!r})")
        print(f"Bot  : {response.answer}")
        show_history(session)
        checks.append((f"after turn {turn} history holds {2 * turn} messages", len(session) == 2 * turn))

    types = [m.type for m in session.get_history()]
    checks.append(("messages alternate human / ai", types == ["human", "ai"] * len(TURNS)))

    print("\n" + "=" * 70)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
