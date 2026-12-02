"""Task 5: RAG Prompt Template.

ChatPromptTemplate with:
  1. System message (RAG instructions: answer only from context, say "I don't know")
  2. MessagesPlaceholder for chat history
  3. Human message for the current question

This script needs no API key and no model: it only renders the prompt.

Run:  python "PART 3 — Prompt with Message History/task5_rag_prompt_template.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.prompts import MessagesPlaceholder  # noqa: E402

from app.prompts import NO_ANSWER_MESSAGE, rag_prompt  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 5: RAG Prompt Template with Message History")
    print("=" * 70)

    print("\nPrompt structure:")
    for i, part in enumerate(rag_prompt.messages, start=1):
        kind = type(part).__name__
        detail = f"(variable_name='{part.variable_name}')" if isinstance(part, MessagesPlaceholder) else ""
        print(f"  {i}. {kind} {detail}")
    print(f"\nInput variables: {sorted(rag_prompt.input_variables)}")

    history = [
        HumanMessage(content="What is RAG?"),
        AIMessage(content="RAG combines an LLM with retrieval from external documents."),
    ]
    messages = rag_prompt.format_messages(
        context="[1] (source: demo.txt)\nRAG retrieves passages and gives them to the LLM.",
        chat_history=history,
        question="Explain more.",
    )

    print("\n--- Rendered prompt (what the LLM actually receives) ---")
    for message in messages:
        print(f"\n[{type(message).__name__}]\n{message.content}")

    system_text = messages[0].content
    print("\n" + "=" * 70)
    checks = {
        "instructs: answer only from retrieved context": "ONLY from the retrieved context" in system_text,
        'instructs: say "I don\'t know" when not found': NO_ANSWER_MESSAGE in system_text and "I don't know" in system_text,
        "history sits between system and human message": [type(m).__name__ for m in messages]
        == ["SystemMessage", "HumanMessage", "AIMessage", "HumanMessage"],
        "empty history is accepted (first turn)": len(
            rag_prompt.format_messages(context="x", chat_history=[], question="q")
        ) == 2,
    }
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
