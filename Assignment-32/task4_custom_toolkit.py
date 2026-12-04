"""Task 4: Create a Custom Toolkit.

A toolkit groups several tools so they can be handed to an agent with one call.
CompanyToolkit (app/company_tools.py) groups:
  - company_policy_lookup      policy lookup (mock data)
  - employee_database_query    simple, read-only SQL database query (SQLite, mock data)
  - current_datetime           date / time tool
  - document_search            keyword search over the company documents

No LLM and no API key are needed: every tool is tested directly.

Run:  python "PART 2 — Creating Custom Tools & Toolkits/task4_custom_toolkit.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.tools import BaseToolkit  # noqa: E402

from app.company_tools import CompanyToolkit  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 4: Custom Toolkit - CompanyToolkit")
    print("=" * 70)
    toolkit = CompanyToolkit()
    tools = toolkit.get_tools()
    print(f"CompanyToolkit is a BaseToolkit: {isinstance(toolkit, BaseToolkit)}")
    print(f"Tools in the toolkit: {len(tools)}\n")
    for tool in tools:
        first_line = " ".join(tool.description.split())[:95]
        print(f"  - {tool.name:<26} args={list(tool.args)} | {first_line}...")

    tests = [
        ("company_policy_lookup", {"query": "remote work"}, "3 days"),
        ("employee_database_query", {"sql_query": "SELECT COUNT(*) FROM employees WHERE department = 'Engineering'"}, "=4"),
        ("employee_database_query", {"sql_query": "SELECT name, role FROM employees WHERE city = 'Vadodara'"}, "Rohan Patel"),
        ("employee_database_query", {"sql_query": "DELETE FROM employees"}, "only a single SELECT"),
        ("employee_database_query", {"sql_query": "SELECT * FROM missing_table"}, "SQL error"),
        ("current_datetime", {"timezone": "Asia/Tokyo"}, "Asia/Tokyo"),
        ("current_datetime", {"timezone": "Mars/Base"}, "unknown timezone"),
        ("document_search", {"query": "reset password"}, "02_it_support_guide.txt"),
        ("document_search", {"query": "spaceship launch"}, "No relevant passages"),
    ]
    by_name = {t.name: t for t in tools}
    results = [len(tools) >= 3]
    print(f"\n[{'PASS' if results[0] else 'FAIL'}] toolkit groups at least 3 tools")
    for name, args, expected in tests:
        output = by_name[name].invoke(args)
        ok = expected.lower() in output.lower()
        results.append(ok)
        print(f"\n{name}  {args}\n  -> {' | '.join(output.splitlines())[:240]}\n  [{'PASS' if ok else 'FAIL'}] contains {expected!r}")

    without_docs = CompanyToolkit(include_documents=False).get_tools()
    ok = [t.name for t in without_docs] == [t.name for t in tools[:-1]]
    results.append(ok)
    print(f"\n[{'PASS' if ok else 'FAIL'}] toolkit option include_documents=False drops document_search")

    print("\n" + "=" * 70)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
