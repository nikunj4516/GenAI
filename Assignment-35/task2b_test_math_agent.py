"""Task 2 (part 2): Test the Text-to-Math Agent.

Test sets
  * Arithmetic word problems
  * Percentage problems
  * Simple algebra

Each problem has a known correct answer. The agent must (a) use a math tool and (b) give the right
numbers in its 'Answer:' line. The reasoning trace is printed so you can follow every step.

Run:  python "PART 2 — Build Text-to-Math Agent/task2b_test_math_agent.py"
Optional: add --quiet to hide the traces.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.math_agent import MathAgentError, MathSolver, extract_numbers, format_trace  # noqa: E402

# (category, problem, expected numbers that must appear in the 'Answer:' line)
TESTS = [
    ("Arithmetic",
     "Riya buys 3 notebooks at 45 rupees each and 2 pens at 12 rupees each. She pays with a 500 rupee "
     "note. How much change does she get?", [341]),
    ("Arithmetic",
     "A train travels at 72 km/h for 2.5 hours. How far does it travel in kilometres?", [180]),
    ("Percentage",
     "A jacket costs 2,400 rupees. It gets a 15% discount, and then 18% GST is added to the discounted "
     "price. What is the final price?", [2407.2]),
    ("Percentage", "What percentage is 45 of 180?", [25]),
    ("Percentage",
     "The population of a town grew from 8,000 to 9,200. What is the percentage increase?", [15]),
    ("Algebra", "Solve for x: 3x + 7 = 25", [6]),
    ("Algebra", "The sum of two consecutive integers is 85. Find the two integers.", [42, 43]),
    ("Algebra",
     "The length of a rectangle is 3 cm more than twice its width, and its perimeter is 54 cm. "
     "Find the width and the length.", [8, 19]),
]


def main() -> int:
    quiet = "--quiet" in sys.argv
    print("=" * 70)
    print("TASK 2 (part 2): Testing the Text-to-Math Agent")
    print("=" * 70)
    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1

    results: dict[str, list[bool]] = {}
    for number, (category, problem, expected) in enumerate(TESTS, start=1):
        print(f"\n{'=' * 70}\nTest {number} [{category}]\n{'=' * 70}\nProblem: {problem}")
        solver = MathSolver(llm)  # fresh agent per problem: no memory carried over
        try:
            solved = solver.solve(problem)
        except MathAgentError as exc:
            print(f"[FAIL] {exc}")
            results.setdefault(category, []).append(False)
            continue

        if not quiet:
            print("\n" + format_trace(solved))
        found = extract_numbers(solved.answer_line)
        values_ok = all(any(abs(f - e) <= 0.01 for f in found) for e in expected)
        tool_ok = bool(set(solved.tools_used) & {"calculator", "solve_equation"})
        finished_ok = not solved.stopped_early
        print(f"\nAnswer line: {solved.answer_line!r} | expected {expected} | "
              f"tools {solved.tools_used} | {solved.elapsed_seconds:.2f}s")
        print(f"[{'PASS' if values_ok else 'FAIL'}] correct numbers in the answer")
        print(f"[{'PASS' if tool_ok else 'FAIL'}] used a math tool")
        print(f"[{'PASS' if finished_ok else 'FAIL'}] finished within the step limit")
        results.setdefault(category, []).append(values_ok and tool_ok and finished_ok)

    print("\n" + "=" * 70)
    total = passed = 0
    for category, outcomes in results.items():
        print(f"{category:<11}: {sum(outcomes)}/{len(outcomes)} passed")
        total += len(outcomes)
        passed += sum(outcomes)
    print(f"{'TOTAL':<11}: {passed}/{total} passed")
    return 0 if passed == total == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
