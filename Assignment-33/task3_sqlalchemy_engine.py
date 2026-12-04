"""
PART 2 - Task 3: Create SQLAlchemy Engine

  1. Use SQLAlchemy to create a database engine
  2. Connect the engine to company.db
  3. Test the connection by fetching the table names

No LLM needed.   Run:  python PART2_LangChain_Database_Engine/task3_sqlalchemy_engine.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from sqlalchemy import create_engine, inspect, text

import db


def main():
    print("=" * 70)
    print("TASK 3: CREATE SQLALCHEMY ENGINE")
    print("=" * 70)
    if not os.path.exists(config.SQLITE_FILE):
        print("\ncompany.db does not exist yet. Run Task 1 and Task 2 first:")
        print("  python PART1_SQLite_Database/task1_create_database.py\n  python PART1_SQLite_Database/task2_insert_sample_data.py")
        sys.exit(1)

    engine = create_engine(db.sqlite_uri())                  # sqlite:///<path>/company.db
    print(f"\nEngine created : {engine}")
    print(f"Dialect        : {engine.dialect.name}")

    with engine.connect() as conn:
        print(f"Connection     : opened ({conn.execute(text('SELECT sqlite_version()')).scalar()} = SQLite version)")

    names = inspect(engine).get_table_names()
    print(f"\nTable names fetched with inspect(engine).get_table_names():\n  {names}")
    ok = set(names) == {"employees", "sales"}
    print(f"\n{'PASS' if ok else 'FAIL'}: the engine is connected to company.db and finds the tables employees and sales.")
    print("Next: Task 4 wraps the same database in LangChain's SQLDatabase.")


if __name__ == "__main__":
    main()
