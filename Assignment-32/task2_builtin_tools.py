"""Task 2: Built-in Tools in LangChain.

Tools used (3):
  1. Calculator       - arithmetic (safe AST evaluator; LangChain's old llm-math chain is deprecated)
  2. Wikipedia        - langchain_community WikipediaQueryRun
  3. Web search       - langchain_community DuckDuckGoSearchRun (no API key needed)

Steps: initialise the tools, test each one individually, print the outputs.
Wikipedia and web search need an internet connection. No LLM or API key is needed here.

Run:  python "PART 1 — Tools in AI Agents/task2_builtin_tools.py"
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.builtin_tools import calculator, build_web_search, build_wikipedia  # noqa: E402


def show(text: str, limit: int = 600) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def main() -> int:
    print("=" * 70)
    print("TASK 2: Built-in Tools in LangChain")
    print("=" * 70)

    print("\n[1] Initialising tools ...")
    tools = {"calculator": calculator}
    for label, builder in (("wikipedia", build_wikipedia), ("duckduckgo_search", build_web_search)):
        try:
            tools[label] = builder()
        except Exception as exc:  # missing package, ...
            print(f"[FAIL] could not initialise {label}: {type(exc).__name__}: {exc}")
            print("       Run: pip install -r requirements.txt")
    for name, tool in tools.items():
        print(f"  - {name:<18} ({type(tool).__name__}) args: {list(tool.args)}")
    initialised = len(tools) >= 3
    print(f"[{'PASS' if initialised else 'FAIL'}] at least 3 built-in tools initialised ({len(tools)})")

    tests = [
        ("calculator", {"expression": "12 * (3 + 4) / 2"}, "42"),
        ("calculator", {"expression": "sqrt(144) + 2 ** 5"}, "44"),
        ("wikipedia", {"query": "Alan Turing"}, "turing"),
        ("duckduckgo_search", {"query": "LangChain framework for LLM applications"}, ""),
    ]
    print("\n[2] Testing each tool individually ...")
    results = [initialised]
    for name, args, expected in tests:
        print(f"\n--- {name}  input={args}")
        tool = tools.get(name)
        if tool is None:
            print("[FAIL] tool not available")
            results.append(False)
            continue
        started = time.perf_counter()
        try:
            output = tool.invoke(args)
        except Exception as exc:
            print(f"[FAIL] {type(exc).__name__}: {exc}")
            if name != "calculator":
                print("       This tool needs an internet connection (and may be rate-limited).")
            results.append(False)
            continue
        elapsed = time.perf_counter() - started
        print(f"Output ({elapsed:.2f}s): {show(output)}")
        ok = bool(str(output).strip()) and (expected.lower() in str(output).lower() if expected else True)
        print(f"[{'PASS' if ok else 'FAIL'}] returned a sensible result")
        results.append(ok)

    print("\n" + "=" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
