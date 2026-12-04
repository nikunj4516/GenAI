"""
PART 4 - Task 5: Initialize the SQL Toolkit

  1. Create a SQLDatabaseToolkit from the SQLDatabase object and an LLM (OpenAI / Ollama / Groq)
  2. Explore the built-in tools (query SQL database, get table info, ...)

The toolkit only BUNDLES the tools; the LLM is used by the query-checker tool and later by the agent (Task 6).
Without an LLM (no key) the tools are still listed and run; only the query checker is skipped.

Run:  python PART4_SQL_Toolkit_Agent/task5_sql_toolkit.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import db
import models


def main():
    print("=" * 70)
    print("TASK 5: INITIALIZE THE SQL TOOLKIT")
    print("=" * 70)
    if not os.path.exists(config.SQLITE_FILE):
        print("\ncompany.db does not exist yet. Run Task 1 and Task 2 first.")
        sys.exit(1)

    real_llm = True
    try:
        llm = models.get_llm()
        print(f"\nLLM      : {models.provider_label()}")
    except models.ModelNotConfigured as error:
        real_llm = False
        llm = FakeListChatModel(responses=["(no LLM available)"])
        print("\nNo LLM available - the tools are listed and run, only the query checker (which needs an LLM) is skipped:")
        print("  " + str(error).replace("\n", "\n  "))

    sql_db = SQLDatabase(db.sqlite_engine(read_only=True))          # read-only: the toolkit can only read
    toolkit = SQLDatabaseToolkit(db=sql_db, llm=llm)
    tools = toolkit.get_tools()
    print(f"Database : company.db (dialect {sql_db.dialect}), opened read-only")
    print(f"\ntoolkit = SQLDatabaseToolkit(db=sql_db, llm=llm)  ->  {len(tools)} built-in tools:\n")
    for tool in tools:
        print(f"  * {tool.name}   ({type(tool).__name__})")
        print(f"      {tool.description}\n")
    by_name = {t.name: t for t in tools}

    print("-" * 70 + "\nTRYING THE TOOLS ONE BY ONE (a tool demo - in Task 6 the AGENT calls them itself)\n" + "-" * 70)
    print("\n[1] sql_db_list_tables  -> which tables exist?")
    listed = by_name["sql_db_list_tables"].invoke("")
    print("    " + listed)

    print("\n[2] sql_db_schema  -> columns and sample rows of the table 'employees'")
    info = by_name["sql_db_schema"].invoke("employees")
    print("    " + info.strip().replace("\n", "\n    "))

    print("\n[3] sql_db_query  -> runs a SQL query and returns the rows (here only a tool demo query, not an answer)")
    rows = by_name["sql_db_query"].invoke("SELECT COUNT(*) FROM employees")
    print(f"    SELECT COUNT(*) FROM employees  ->  {rows}")
    refused = by_name["sql_db_query"].invoke("DELETE FROM employees")
    print(f"    DELETE FROM employees           ->  {' '.join(str(refused).split())[:110]}")

    print("\n[4] sql_db_query_checker  -> asks the LLM to double-check a query before it runs")
    if real_llm:
        try:
            print("    " + by_name["sql_db_query_checker"].invoke("SELECT name FROM employees WHERE salary > 90000").strip().replace("\n", "\n    "))
        except Exception as error:
            models.fail_llm(error)
    else:
        print("    skipped - needs an LLM.")

    ok = {"sql_db_query", "sql_db_schema", "sql_db_list_tables", "sql_db_query_checker"} <= set(by_name) and "employees" in listed and "Error" in str(refused)
    print(f"\n{'PASS' if ok else 'FAIL'}: the toolkit provides the four tools, they read the database, and a write is refused.")
    print("Next: Task 6 gives these tools to an agent.")


if __name__ == "__main__":
    main()
