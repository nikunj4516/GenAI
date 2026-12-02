"""Task 8: Trimming Chat History.

Limit history by number of messages OR token length; the oldest messages are removed first.
Part A needs no API key. Part B runs the live bot with a tiny limit (needs GROQ_API_KEY).

Run:  python "PART 4 — Q&A RAG Chain with Message History/task8_trim_chat_history.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError  # noqa: E402
from app.history import ChatSession, approximate_token_count, trim_history  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.rag_chain import AssistantError, ConversationalRAG, build_components  # noqa: E402
from app.vector_store import VectorStoreError  # noqa: E402


def synthetic_history(turns: int) -> list:
    messages = []
    for i in range(1, turns + 1):
        messages.append(HumanMessage(content=f"Question {i}: " + "word " * 20))
        messages.append(AIMessage(content=f"Answer {i}: " + "word " * 40))
    return messages


def label(messages) -> list[str]:
    return [m.content.split(":")[0] for m in messages]


def main() -> int:
    checks: list[tuple[str, bool]] = []
    print("=" * 70)
    print("TASK 8 - PART A: trimming logic (no API key needed)")
    print("=" * 70)
    history = synthetic_history(5)
    print(f"Full history: {len(history)} messages, ~{approximate_token_count(history)} tokens")
    print(f"Contents    : {label(history)}")

    by_count = trim_history(history, mode="messages", max_messages=4)
    print(f"\nMode 'messages', limit 4  -> {label(by_count)}")
    checks.append(("message limit keeps the newest 4 messages", label(by_count) == ["Question 4", "Answer 4", "Question 5", "Answer 5"]))

    by_tokens = trim_history(history, mode="tokens", max_tokens=150)
    print(f"Mode 'tokens', limit 150  -> {label(by_tokens)}  (~{approximate_token_count(by_tokens)} tokens)")
    checks.append(("token limit respected", approximate_token_count(by_tokens) <= 150))
    checks.append(("oldest messages are dropped first", by_tokens[-1].content.startswith("Answer 5")))
    checks.append(("trimmed history starts with a human message", by_tokens[0].type == "human"))

    odd = trim_history(history, mode="messages", max_messages=5)
    print(f"Mode 'messages', limit 5  -> {label(odd)}  (never starts with an AI message)")
    checks.append(("odd limit still starts with a human message", odd[0].type == "human"))
    checks.append(("no trimming when under the limit", len(trim_history(history[:2], "messages", 6)) == 2))

    print("\nConfigured defaults: "
          f"mode={config.HISTORY_TRIM_MODE}, MAX_HISTORY_MESSAGES={config.MAX_HISTORY_MESSAGES}, "
          f"MAX_HISTORY_TOKENS={config.MAX_HISTORY_TOKENS}")

    print("\n" + "=" * 70)
    print("TASK 8 - PART B: live bot, limit = 4 messages (2 turns)")
    print("=" * 70)
    try:
        retriever, llm, _ = build_components()
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[SKIPPED] {exc}")
    else:
        session = ChatSession(session_id="task8", mode="messages", max_messages=4)
        bot = ConversationalRAG(retriever, llm, session=session)
        questions = [
            "What is RAG?",
            "Why is chunking needed?",
            "What is FAISS?",
            "What is cosine similarity?",
            "Why use a retriever with k set to a small number?",
        ]
        for turn, question in enumerate(questions, start=1):
            try:
                bot.ask(question)
            except AssistantError as exc:
                print(f"[ERROR] {exc}")
                return 1
            kept = [m.content[:45] for m in session.get_history() if m.type == "human"]
            print(f"Turn {turn}: history = {len(session)} messages | questions still remembered: {kept}")
            checks.append((f"turn {turn}: history never exceeds 4 messages", len(session) <= 4))
        checks.append(("oldest question was trimmed away", all("What is RAG?" not in m.content for m in session.get_history())))
        checks.append(("total turns counted incl. trimmed ones", session.turns == len(questions)))

    print("\n" + "=" * 70)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
