"""
run_all.py - runs all tasks in order (the written answers are in PART6_Observations_Insights/observations_insights.md).

A task that cannot run (no LLM key, MySQL not running) prints why, and the next task continues.
Part 3 needs a running MySQL server and the right user/password in .env.

Run:  python run_all.py
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TASKS = [
    ("Task 1", "PART1_SQLite_Database/task1_create_database.py"),
    ("Task 2", "PART1_SQLite_Database/task2_insert_sample_data.py"),
    ("Task 3", "PART2_LangChain_Database_Engine/task3_sqlalchemy_engine.py"),
    ("Task 4", "PART2_LangChain_Database_Engine/task4_langchain_sqldatabase.py"),
    ("Part 3.1", "PART3_MySQL_Workbench/part3_task1_create_mysql_database.py"),
    ("Part 3.2", "PART3_MySQL_Workbench/part3_task2_connect_mysql.py"),
    ("Task 5", "PART4_SQL_Toolkit_Agent/task5_sql_toolkit.py"),
    ("Task 6", "PART4_SQL_Toolkit_Agent/task6_sql_agent.py"),
    ("Task 7", "PART4_SQL_Toolkit_Agent/task7_chat_with_sql.py"),
    ("Task 8", "PART5_Agent_Safety/task8_ambiguous_queries.py"),
]


def main():
    status = {}
    for name, path in TASKS:
        print("\n" + "#" * 70 + f"\n# {name}: {path}\n" + "#" * 70)
        sys.argv = [path]
        try:
            runpy.run_path(os.path.join(ROOT, path), run_name="__main__")
            status[name] = "done"
        except SystemExit as stop:
            status[name] = "done" if stop.code in (None, 0) else "skipped (see message above)"
        except Exception as error:
            status[name] = f"ERROR: {type(error).__name__}: {error}"
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    for name, result in status.items():
        print(f"  {name:<9}{result}")
    print("  Observations  read PART6_Observations_Insights/observations_insights.md")


if __name__ == "__main__":
    main()
