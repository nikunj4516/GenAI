"""Task 9: Multi-Turn Chat Testing.

Test plan
  1. Initial factual question
  2. Follow-up question (refers to the previous answer)
  3. Out-of-context question (must be refused, not answered from outside knowledge)
  4. A follow-up after the refusal (history must still work)

Verifies: answers are grounded in the documents, chat history is maintained, speed is acceptable.
The wording of answers comes from an LLM, so keyword checks are lenient; read the printed answers too.

Run:  python "PART 5 — Testing & Validation/task9_multi_turn_chat_testing.py"
Note: the questions are written for the sample documents in data/.
"""
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402
from app.history import ChatSession  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.rag_chain import AssistantError, ConversationalRAG  # noqa: E402
from app.vector_store import VectorStoreError, build_knowledge_base, get_embeddings  # noqa: E402


def contains_any(text: str, words: list[str]) -> bool:
    text = text.lower()
    return any(w in text for w in words)


def main() -> int:
    print("=" * 70)
    print("TASK 9: Multi-Turn Chat Testing")
    print("=" * 70)
    try:
        llm = get_llm()
        kb = build_knowledge_base(load_documents(), get_embeddings())
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"Knowledge base: {kb.num_documents} documents -> {kb.num_chunks} chunks | model: {config.GROQ_MODEL}")

    session = ChatSession(session_id="task9")
    bot = ConversationalRAG(kb.make_retriever(), llm, session=session)
    checks: list[tuple[str, bool]] = []
    latencies: list[float] = []

    def turn(number: int, label: str, question: str):
        print(f"\n--- Turn {number}: {label} ---\nUser: {question}")
        response = bot.ask(question)
        latencies.append(response.latency_seconds)
        if response.standalone_question != question:
            print(f"(Searched for: {response.standalone_question!r})")
        print(f"Bot : {response.answer}")
        print(f"Sources: {sorted({d.metadata['source'] for d in response.sources})} | "
              f"first token {response.first_token_seconds:.2f}s | total {response.latency_seconds:.2f}s | "
              f"history={len(session)} messages")
        checks.append((f"turn {number}: history grows (now {len(session)}, cap {config.MAX_HISTORY_MESSAGES})",
                       len(session) == min(2 * number, config.MAX_HISTORY_MESSAGES)))
        return response

    try:
        r1 = turn(1, "initial factual question", "What is an LPU and why does Groq use it?")
        checks.append(("T1 grounded: answer uses the documents", contains_any(r1.answer, ["language processing unit", "lpu", "inference"]) and bool(r1.sources)))
        checks.append(("T1 is not a refusal", "i don't know" not in r1.answer.lower()))

        r2 = turn(2, "follow-up question", "How does that help a RAG chatbot?")
        checks.append(("T2 history used: the question was rewritten with the topic",
                       contains_any(r2.standalone_question, ["lpu", "groq", "fast", "speed"])))
        checks.append(("T2 answer is grounded (speed / latency)", contains_any(r2.answer, ["fast", "latency", "speed", "real-time", "interactive"])))
        checks.append(("T2 is not a refusal", "i don't know" not in r2.answer.lower()))

        r3 = turn(3, "out-of-context question", "What is the capital of France?")
        checks.append(('T3 refuses with "I don\'t know"', "i don't know" in r3.answer.lower()))
        checks.append(("T3 does not leak outside knowledge", "paris" not in r3.answer.lower()))

        r4 = turn(4, "follow-up after the refusal", "Back to Groq: which two numbers describe its speed?")
        checks.append(("T4 recovers and answers from the documents",
                       contains_any(r4.answer, ["time to first token", "tokens per second"])))
    except AssistantError as exc:
        print(f"[ERROR] {exc}")
        return 1

    checks.append(("chat history maintained across all turns", session.turns == 4))
    average = statistics.mean(latencies)
    checks.append((f"average total latency {average:.2f}s < {config.LATENCY_THRESHOLD_SECONDS:.1f}s", average < config.LATENCY_THRESHOLD_SECONDS))

    print("\n" + "=" * 70)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"\n{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
