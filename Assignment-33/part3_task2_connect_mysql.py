"""
PART 3 - Task 2: Connect the MySQL (Workbench) database with code

Connects SQLAlchemy and LangChain's SQLDatabase to the MySQL database created in Task 1 (the same database you see in
MySQL Workbench), lists its tables and schema, and shows that the connection is READ ONLY when it is opened the way the
agent opens it.

Connection URL pattern (pymysql driver):   mysql+pymysql://USER:PASSWORD@HOST:PORT/DATABASE
No LLM needed.   Run:  python PART3_MySQL_Workbench/part3_task2_connect_mysql.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.utilities import SQLDatabase
from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError

import db


def main():
    print("=" * 70)
    print("PART 3 - TASK 2: CONNECT TO MYSQL FROM CODE")
    print("=" * 70)
    print(f"\nConnection URL : {db.mysql_uri_masked()}   (password hidden)")
    try:
        db.check_mysql()
    except db.MySQLNotReady as error:
        print("\n" + str(error))
        sys.exit(1)

    engine = db.mysql_engine()
    with engine.connect() as conn:
        print(f"Connected      : yes, server version {conn.execute(text('SELECT VERSION()')).scalar()}")
        print(f"Current database: {conn.execute(text('SELECT DATABASE()')).scalar()}")
    names = inspect(engine).get_table_names()
    print(f"Tables (SQLAlchemy inspect): {sorted(names)}")

    sql_db = SQLDatabase.from_uri(db.mysql_uri())
    print(f"\nLangChain SQLDatabase.from_uri(<mysql url>)  ->  dialect: {sql_db.dialect}")
    print(f"Usable tables: {sorted(sql_db.get_usable_table_names())}")
    print("\nSchema information:")
    print("-" * 70)
    print(sql_db.get_table_info())
    print("-" * 70)

    print("\nRead-only connection (the way the agent connects):")
    safe = SQLDatabase(db.mysql_engine(read_only=True))
    print("  SELECT works :", safe.run("SELECT COUNT(*) FROM departments"))
    result = safe.run_no_throw("DELETE FROM departments")      # run_no_throw returns the error text, like the agent tool
    print("  DELETE is refused by the database:", " ".join(str(result).split())[:140])
    with engine.connect() as conn:
        still = conn.execute(text("SELECT COUNT(*) FROM departments")).scalar()
    ok = sorted(names) == ["departments", "projects"] and still == len(config.DEPARTMENTS)
    print(f"  rows still in departments: {still}")
    print(f"\n{'PASS' if ok else 'FAIL'}: connected to MySQL, tables found, and the read-only guard kept the data safe.")
    print("Next: Part 4 gives the SQL agent access to both databases.")


if __name__ == "__main__":
    main()
