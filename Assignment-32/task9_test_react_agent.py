"""Task 9: Testing the ReAct Agent.

  1. Factual question          (should use Wikipedia; needs internet)
  2. Calculation question      (should use the calculator)
  3. Multi-step reasoning      (database query, THEN calculator)

The full reasoning trace (Thought / Action / Action Input / Observation) is printed for each.
Answer wording comes from an LLM, so the checks look for key facts, not exact sentences.

Run:  python "PART 4 — Creating a ReAct AI Agent/task9_test_react_agent.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent import AgentAssistant, AgentError, default_tools, format_trace  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402

# (label, question, tools that must appear in the trace, substrings of which ANY must be in the answer, min steps)
TESTS = [
    ("1. Factual question (Wikipedia)",
     "Who created the Python programming language, and in which year was it first released?",
     {"wikipedia"}, ["guido"], 1),
    ("2. Calculation question",
     "What is 18% of 2,450, plus 125?",
     {"calculator"}, ["566"], 1),
    ("3. Multi-step reasoning",
     "Look up the Engineering employees in the company database, then calculate the total cost "
     "if each of them receives a bonus of 1500 dollars.",
     {"employee_database_query", "calculator"}, ["6000"], 2),
]


def main() -> int:
    print("=" * 70)
    print("TASK 9: Testing the ReAct Agent")
    print("=" * 70)
    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1

    results = []
    for label, question, must_use, any_of, min_steps in TESTS:
        print(f"\n{'=' * 70}\nTEST {label}\n{'=' * 70}")
        agent = AgentAssistant(llm, default_tools())  # fresh agent: no memory between tests
        try:
            run = agent.ask(question)
        except AgentError as exc:
            print(f"[FAIL] {exc}")
            results.append(False)
            continue

        print(format_trace(run))
        print(f"\n({len(run.steps)} step(s), {run.elapsed_seconds:.2f}s)")
        answer = run.answer.lower().replace(",", "")
        used_ok = must_use.issubset(set(run.tools_used))
        answer_ok = any(token in answer for token in any_of)
        steps_ok = len(run.steps) >= min_steps and not run.stopped_early
        print(f"[{'PASS' if used_ok else 'FAIL'}] used tools {sorted(must_use)} (actually used: {run.tools_used})")
        print(f"[{'PASS' if answer_ok else 'FAIL'}] answer contains one of {any_of}")
        print(f"[{'PASS' if steps_ok else 'FAIL'}] at least {min_steps} reasoning step(s) and finished normally")
        if label.startswith("1") and not used_ok:
            print("       (Wikipedia needs an internet connection.)")
        results.append(used_ok and answer_ok and steps_ok)

    print("\n" + "=" * 70)
    print(f"{sum(results)}/{len(results)} tests passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
