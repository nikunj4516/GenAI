"""Task 5: RAG Prompt Template.

A ChatPromptTemplate that
  - injects the retrieved context
  - accepts the user question
  - instructs the model to answer ONLY from the context

Needs no API key and no model: it only renders the prompt.

Run:  python "PART 2 — RAG Backend Pipeline/task5_rag_prompt_template.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from app.prompts import NO_ANSWER_MESSAGE, rag_prompt  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 5: RAG Prompt Template")
    print("=" * 70)

    context = "[1] (source: demo.txt)\nGroq runs models on its own chip called the LPU."
    messages = rag_prompt.format_messages(context=context, question="What chip does Groq use?", chat_history=[])

    print("\n--- Rendered prompt (first turn, no history) ---")
    for message in messages:
        print(f"\n[{type(message).__name__}]\n{message.content}")

    followup = rag_prompt.format_messages(
        context=context,
        question="Why was it designed that way?",
        chat_history=[HumanMessage(content="What chip does Groq use?"), AIMessage(content="The LPU.")],
    )
    print("\n--- Follow-up turn: history is inserted before the new question ---")
    print([type(m).__name__ for m in followup])

    system_text = messages[0].content
    checks = {
        "injects the retrieved context": context in system_text,
        "accepts the user question": messages[-1].content == "What chip does Groq use?",
        "instructs: answer ONLY from the context": "ONLY from the retrieved context" in system_text,
        'instructs: say "I don\'t know" when missing': NO_ANSWER_MESSAGE in system_text and "I don't know" in system_text,
        "follow-up turn adds the history": [type(m).__name__ for m in followup]
        == ["SystemMessage", "HumanMessage", "AIMessage", "HumanMessage"],
    }
    print("\n" + "=" * 70)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
