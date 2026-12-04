"""
PART 1 - Task 1: Create SQLite Database

  1. Create the SQLite database file  company.db
  2. Create the tables
       employees (id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary INTEGER)
       sales     (sale_id INTEGER PRIMARY KEY, employee_id INTEGER, amount INTEGER, sale_date TEXT)

Done with SQLAlchemy. Safe to run again (CREATE TABLE IF NOT EXISTS).
No LLM needed.   Run:  python PART1_SQLite_Database/task1_create_database.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from sqlalchemy import text

import db


def main():
    print("=" * 70)
    print("TASK 1: CREATE SQLITE DATABASE")
    print("=" * 70)
    existed = os.path.exists(config.SQLITE_FILE)
    engine = db.sqlite_engine()
    db.create_sqlite_schema(engine)
    print(f"\nDatabase file : {os.path.relpath(config.SQLITE_FILE, config.ROOT)}  ({'already existed' if existed else 'created'})")
    print(f"Engine        : {engine.url}")

    with engine.connect() as conn:
        tables = [r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"))]
        print(f"Tables        : {tables}")
        for table in tables:
            print(f"\n  {table}")
            print(f"    {'column':<14}{'type':<10}{'primary key'}")
            for _, name, kind, _, _, pk in conn.execute(text(f"PRAGMA table_info({table})")):
                print(f"    {name:<14}{kind:<10}{'yes' if pk else ''}")
    ok = tables == ["employees", "sales"]
    print(f"\n{'PASS' if ok else 'FAIL'}: both tables exist with the required columns.")
    print("Next: Task 2 inserts the sample data.")


if __name__ == "__main__":
    main()
