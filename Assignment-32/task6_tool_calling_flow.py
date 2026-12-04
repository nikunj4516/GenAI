"""Task 6: Tool Calling Flow.

    User Query -> LLM -> Tool Selection -> Tool Execution -> Final Answer

Tested with queries that need: a single tool, multiple tools (at once and one after another),
and no tool at all. The loop itself is in app/tool_calling.py.

Run:  python "PART 3 — Tool Binding & Tool Calling/task6_tool_calling_flow.py"
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.agent import default_tools  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.tool_calling import run_tool_calling  # noqa: E402

# (label, query, tools that must be used, substring expected in the answer or "")
CASES = [
    ("SINGLE tool", "What is 15% of 2480?", {"calculator"}, "372"),
    ("SINGLE tool", "How many employees work in Engineering?", {"employee_database_query"}, "4"),
    ("MULTIPLE tools (independent)", "What day of the week is it in Tokyo, and what is the company's remote work policy?",
     {"current_datetime", "company_policy_lookup"}, "3 days"),
    ("MULTIPLE tools (one after another)",
     "Find out how many people work in Engineering, then calculate the total cost of a 1500 dollar bonus for each of them.",
     {"employee_database_query", "calculator"}, "6000"),
    ("NO tool", "Hello! Please introduce yourself in one sentence.", set(), ""),
]


def printer(kind: str, data: dict) -> None:
    if kind == "llm_call":
        print(f"  [LLM]  call #{data['round']}")
    elif kind == "tool_selection":
        names = ", ".join(f"{c['name']}({c['args']})" for c in data["calls"])
        print(f"  [LLM]  tool selection -> {names}")
    elif kind == "tool_execution":
        print(f"  [TOOL] {data['name']} -> {' | '.join(str(data['observation']).splitlines())[:150]}")
    elif kind == "final_answer":
        print(f"  [LLM]  final answer -> {data['answer']}")


def main() -> int:
    print("=" * 70)
    print("TASK 6: Tool Calling Flow")
    print("=" * 70)
    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1
    tools = default_tools()
    print(f"Model: {config.GROQ_MODEL} | tools: {[t.name for t in tools]}")

    results = []
    for label, query, expected_tools, expected_text in CASES:
        print(f"\n=== {label}\nUser Query: {query}")
        started = time.perf_counter()
        try:
            result = run_tool_calling(llm, tools, query, on_event=printer)
        except Exception as exc:
            print(f"[FAIL] {type(exc).__name__}: {exc}")
            results.append(False)
            continue
        used = set(result.tools_used)
        ok_tools = expected_tools.issubset(used) if expected_tools else not used
        text = result.answer.replace(",", "")
        ok_text = (expected_text in text) if expected_text else bool(result.answer)
        ok = ok_tools and ok_text and result.finished
        results.append(ok)
        print(f"  ({result.llm_calls} LLM call(s), {len(result.steps)} tool call(s), {time.perf_counter() - started:.2f}s)")
        print(f"[{'PASS' if ok else 'FAIL'}] tools used {sorted(used) or 'none'}; expected {sorted(expected_tools) or 'none'}"
              + (f"; answer contains {expected_text!r}" if expected_text else ""))

    print("\n" + "=" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
