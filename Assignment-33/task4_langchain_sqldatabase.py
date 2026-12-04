"""
PART 2 - Task 4: Create LangChain SQLDatabase Object

  1. SQLDatabase.from_uri("sqlite:///company.db")
  2. Inspect the available tables and the schema information

The URI is the relative one from the assignment, so this script first moves into the project folder (where company.db
is). The agent tasks use the absolute path, which works from any folder.

No LLM needed.   Run:  python PART2_LangChain_Database_Engine/task4_langchain_sqldatabase.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.utilities import SQLDatabase


def main():
    print("=" * 70)
    print("TASK 4: LANGCHAIN SQLDatabase OBJECT")
    print("=" * 70)
    os.chdir(config.ROOT)                                    # so that the relative path 'company.db' is found
    if not os.path.exists("company.db"):
        print("\ncompany.db does not exist yet. Run Task 1 and Task 2 first.")
        sys.exit(1)

    sql_db = SQLDatabase.from_uri("sqlite:///company.db")
    print('\nsql_db = SQLDatabase.from_uri("sqlite:///company.db")')
    print(f"Dialect          : {sql_db.dialect}")
    tables = sql_db.get_usable_table_names()
    print(f"Available tables : {sorted(tables)}")

    print("\nSchema information (get_table_info: CREATE TABLE statements + 3 sample rows each):")
    print("-" * 70)
    print(sql_db.get_table_info())
    print("-" * 70)
    print("This text is what the SQL agent reads, so that it knows the tables, columns and data types.")

    print("\nA direct check that the object can run SQL (SQLDatabase.run):")
    print("  employees rows ->", sql_db.run("SELECT COUNT(*) FROM employees"))
    ok = sorted(tables) == ["employees", "sales"]
    print(f"\n{'PASS' if ok else 'FAIL'}: SQLDatabase sees the tables employees and sales.")
    print("Next: Part 3 connects the MySQL (Workbench) database.")


if __name__ == "__main__":
    main()
