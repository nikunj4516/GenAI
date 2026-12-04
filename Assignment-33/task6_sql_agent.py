"""
PART 4 - Task 6: Create the SQL Agent

  1. Create a SQL agent with LangChain (create_sql_agent)
  2. verbose=True: the console shows the agent's steps and the SQL queries it generates
  3. The agent chooses the tools automatically (tool calling)
  4. The same agent talks to BOTH databases: SQLite (company.db) and MySQL (company_db, the Workbench database)

The tools of the two databases carry a prefix (sqlite_... / mysql_...), so the agent knows where each one goes.
If MySQL is not reachable the agent still works with SQLite and says so.

Run:  python PART4_SQL_Toolkit_Agent/task6_sql_agent.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import db
import models
from agent import ask, build_agent


def trace(answer):
    print("\n  --- what the agent did (summary) ---")
    print(f"  tools it chose, in order : {' -> '.join(answer.tools_used())}")
    for database, sql in answer.queries():
        print(f"  SQL it generated [{database}] : {' '.join(sql.split())}")
    print(f"  final answer             : {answer.text}")


def main():
    print("=" * 70)
    print("TASK 6: CREATE THE SQL AGENT")
    print("=" * 70)
    if not os.path.exists(config.SQLITE_FILE):
        print("\ncompany.db does not exist yet. Run Task 1 and Task 2 first.")
        sys.exit(1)
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    mysql_ok, reason = db.mysql_available()
    agent, toolkit = build_agent(llm, use_mysql=mysql_ok, verbose=True)
    print(f"\nLLM      : {models.provider_label()}")
    print(f"Databases: SQLite company.db" + (" + MySQL " + config.MYSQL_DATABASE if mysql_ok else "  (MySQL not connected, see below)"))
    if not mysql_ok:
        print("  " + reason.replace("\n", "\n  "))
    print("Agent    : create_sql_agent(llm, toolkit, agent_type='tool-calling', verbose=True)")
    print("Tools the agent can choose from:")
    for tool in toolkit.get_tools():
        print(f"   - {tool.name}")

    results = []
    try:
        print("\n" + "-" * 70 + "\nQUESTION 1 (data in SQLite)\n" + "-" * 70)
        answer = ask(agent, "How many employees work in the company?")
        trace(answer)
        results.append(("the agent chose tools and wrote SQL for the SQLite question",
                        any(t.startswith("sqlite_") for t in answer.tools_used()) and len(answer.queries()) >= 1))

        if mysql_ok:
            print("\n" + "-" * 70 + "\nQUESTION 2 (data in the MySQL / Workbench database)\n" + "-" * 70)
            answer = ask(agent, "Which department has the largest annual budget?")
            trace(answer)
            results.append(("the agent used a MySQL tool for the MySQL question", any(t.startswith("mysql_") for t in answer.tools_used())))
        else:
            print("\n(Question 2 about the MySQL data is skipped because MySQL is not connected.)")
    except Exception as error:
        models.fail_llm(error)

    print("\nChecks:")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("Next: Task 7 asks the four required questions and verifies the answers.")


if __name__ == "__main__":
    main()
