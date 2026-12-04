"""Task 2 (part 1): Build the Text-to-Math Agent.

A LangChain ReAct agent with
  * an LLM            (ChatGroq)
  * a math tool       (calculator)  + an equation solver for algebra
It must: understand word problems, break them into steps, perform calculations, return the final answer.

Run:  python "PART 2 — Build Text-to-Math Agent/task2a_build_math_agent.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.math_agent import MathAgentError, MathSolver, build_math_prompt, format_trace  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 2 (part 1): Build the Text-to-Math Agent")
    print("=" * 70)

    prompt = build_math_prompt()
    print("\n--- The agent's prompt template ---")
    print(f"Input variables: {sorted(prompt.input_variables)}")
    print(prompt.template)

    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1
    solver = MathSolver(llm)
    print("\n--- Agent ready ---")
    print(f"LLM  : {config.GROQ_MODEL}")
    print(f"Tools: {[t.name for t in solver.tools]}")
    print(f"Max reasoning steps: {solver.max_iterations}")

    problem = ("Riya buys 3 notebooks at 45 rupees each and 2 pens at 12 rupees each. "
               "She pays with a 500 rupee note. How much change does she get?")
    print(f"\n--- A worked example ---\nProblem: {problem}\n")
    try:
        solved = solver.solve(problem)
    except MathAgentError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(format_trace(solved))
    print(f"\n({len(solved.steps)} tool call(s), {solved.elapsed_seconds:.2f}s)")

    checks = {
        "UNDERSTAND + STEPS: the agent reasoned before acting": bool(solved.steps and solved.steps[0].thought),
        "CALCULATE: the agent used a math tool": bool(set(solved.tools_used) & {"calculator", "solve_equation"}),
        "ANSWER: the final answer is correct (341)": solved.value == "341",
        "ANSWER: the answer lists numbered steps": "1." in solved.answer,
    }
    print("\n" + "=" * 70)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
