"""Task 3: Create a Custom Tool.

    @tool
    def company_policy_lookup(query: str) -> str:
        '''Returns company policy information'''

The tool (app/company_tools.py) uses mock policy data. This script tests it on its own,
with no LLM and no API key.

Run:  python "PART 2 — Creating Custom Tools & Toolkits/task3_custom_tool.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.company_tools import company_policy_lookup  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 3: Custom Tool - company_policy_lookup")
    print("=" * 70)
    print(f"Name       : {company_policy_lookup.name}")
    print(f"Description: {' '.join(company_policy_lookup.description.split())}")
    print(f"Arguments  : {company_policy_lookup.args}")

    cases = [
        ("remote work", "3 days"),
        ("How many vacation days do I get?", "24"),
        ("sick leave", "10 paid sick days"),
        ("expense receipts", "$25"),
        ("what is the dress code", "business casual"),
        ("remote work and travel", "per diem"),   # two topics in one query
        ("pizza party budget", "No policy found"),
        ("", "Please provide"),
    ]
    results = []
    for query, expected in cases:
        output = company_policy_lookup.invoke({"query": query})
        ok = expected.lower() in output.lower()
        results.append(ok)
        print(f"\nInput : {query!r}\nOutput: {output}\n[{'PASS' if ok else 'FAIL'}] contains {expected!r}")

    print("\n" + "=" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
