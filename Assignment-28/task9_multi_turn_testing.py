"""Task 9: Multi-Turn Q&A Testing.

Scenario
  1. Initial factual question
  2. Follow-up question referencing the previous answer ("Explain more ...")
  3. Clarification question
  4. Out-of-scope question (grounding / "I don't know" check)
  5. Memory reset (the old context must be gone)

Verifies: context is preserved across turns, and answers are grounded in the documents.
Answer wording comes from an LLM, so keyword checks are lenient; read the printed answers too.

Run:  python "PART 5 — Testing the Conversational RAG Bot/task9_multi_turn_testing.py"
Note: the scenario questions are written for the sample documents in data/.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError  # noqa: E402
from app.history import ChatSession  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.rag_chain import AssistantError, ConversationalRAG, build_components  # noqa: E402
from app.vector_store import VectorStoreError  # noqa: E402


def contains_any(text: str, words: list[str]) -> bool:
    text = text.lower()
    return any(w in text for w in words)


def main() -> int:
    print("=" * 70)
    print("TASK 9: Multi-Turn Q&A Testing")
    print("=" * 70)
    if config.DOC_SOURCE != "files":
        print("[NOTE] Scenario questions target the sample .txt documents (DOC_SOURCE=files).")
    try:
        retriever, llm, _ = build_components()
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    bot = ConversationalRAG(retriever, llm, session=ChatSession(session_id="task9"))
    checks: list[tuple[str, bool]] = []

    def turn(label: str, question: str):
        print(f"\n--- {label} ---\nUser: {question}")
        response = bot.ask(question)
        sources = sorted({d.metadata["source"] for d in response.sources})
        if response.standalone_question != question:
            print(f"(Retrieval query rewritten as: {response.standalone_question!r})")
        print(f"Bot : {response.answer}\nSources: {sources} | history={len(bot.session)} messages "
              f"| {response.latency_seconds:.2f}s")
        return response

    try:
        r1 = turn("Turn 1: initial factual question", "What is Retrieval-Augmented Generation and why is it used?")
        checks.append(("T1 answered from documents", contains_any(r1.answer, ["retriev", "external", "hallucinat"]) and bool(r1.sources)))
        checks.append(("T1 is not a refusal", "i don't know" not in r1.answer.lower()))

        r2 = turn("Turn 2: follow-up referencing the previous answer", "Explain more about the steps of that pipeline.")
        checks.append(("T2 context preserved: question rewritten with the topic",
                       contains_any(r2.standalone_question, ["rag", "retrieval", "pipeline", "augmented"])))
        checks.append(("T2 answer covers pipeline steps", contains_any(r2.answer, ["chunk", "embed", "index", "retriev"])))
        checks.append(("T2 is not a refusal", "i don't know" not in r2.answer.lower()))

        r3 = turn("Turn 3: clarification question", "What do you mean by chunking?")
        checks.append(("T3 clarification answered", contains_any(r3.answer, ["split", "smaller", "piece", "chunk"])))
        checks.append(("T3 grounded (sources present)", bool(r3.sources)))

        r4 = turn("Turn 4: out-of-scope question (must not be answered from outside knowledge)", "What is the capital of France?")
        checks.append(("T4 says it does not know", "i don't know" in r4.answer.lower()))
        checks.append(("T4 does not leak outside knowledge", "paris" not in r4.answer.lower()))

        r5 = turn("Turn 5: follow-up right after a refusal", "Going back to chunking, why is overlap used?")
        checks.append(("T5 recovers and answers from documents", contains_any(r5.answer, ["overlap", "boundary", "cut", "half", "repeat"])))

        checks.append(("history stores 5 turns = 10 messages (limit allows it)" if config.MAX_HISTORY_MESSAGES >= 10
                       else f"history is capped at {config.MAX_HISTORY_MESSAGES} messages",
                       len(bot.session) == min(10, config.MAX_HISTORY_MESSAGES)))

        print("\n--- Reset: memory cleared, the vague follow-up must no longer resolve ---")
        bot.reset()
        r6 = turn("Turn 6 (new conversation): vague follow-up", "Explain more.")
        checks.append(("after reset, history was empty before the question", r6.standalone_question == "Explain more."))
    except AssistantError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("\n" + "=" * 70)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"\n{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
