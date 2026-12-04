"""Task 5: Tool Binding to the LLM.

  1. Bind the tools to ChatGroq with `llm.bind_tools(tools)`
  2. Let the LLM decide WHEN to call WHICH tool

Here the tools are NOT executed: we only look at the LLM's decision (`ai_message.tool_calls`).
Task 6 executes them and completes the loop.

Run:  python "PART 3 — Tool Binding & Tool Calling/task5_tool_binding.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.agent import default_tools  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.tool_calling import bind_tools, message_text  # noqa: E402

# (label, query, tools the LLM should pick - empty = no tool)
CASES = [
    ("Math -> one tool", "What is 15% of 2480?", {"calculator"}),
    ("Company policy -> one tool", "How many vacation days do I get per year?", {"company_policy_lookup"}),
    ("Database -> one tool", "How many employees work in the Sales department?", {"employee_database_query"}),
    ("Two questions -> two tools", "What day of the week is it in Tokyo, and what is the remote work policy?",
     {"current_datetime", "company_policy_lookup"}),
    ("Chit-chat -> no tool", "Hello! Please introduce yourself in one sentence.", set()),
]


def main() -> int:
    print("=" * 70)
    print("TASK 5: Tool Binding")
    print("=" * 70)
    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1

    tools = default_tools()
    llm_with_tools = bind_tools(llm, tools)
    print(f"Model: {config.GROQ_MODEL}")
    print(f"Bound {len(tools)} tools: {[t.name for t in tools]}")
    print(f"Type after binding: {type(llm_with_tools).__name__} (the tool schemas are sent with every request)")

    results = []
    for label, query, expected in CASES:
        print(f"\n--- {label}\nUser: {query}")
        try:
            ai = llm_with_tools.invoke(query)
        except Exception as exc:
            print(f"[FAIL] LLM call failed ({type(exc).__name__}): {exc}")
            results.append(False)
            continue
        chosen = {c["name"] for c in ai.tool_calls}
        if ai.tool_calls:
            for call in ai.tool_calls:
                print(f"LLM decided to call: {call['name']}({call['args']})")
        else:
            print(f"LLM decided no tool is needed. It answered: {message_text(ai)[:160]!r}")
        ok = chosen == expected
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] expected tools: {sorted(expected) or 'none'}")

    print("\n" + "=" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
