"""
PART 3 - Task 1: Create a MySQL (Workbench) database to store data

MySQL Workbench is the visual tool; the database itself lives on a MySQL server. This script creates, on that server,
the database  company_db  with the tables  departments  and  projects  and fills them (the same as setup_mysql.sql,
which you can run inside Workbench instead).

Before you run it
  1. MySQL Server is installed and running (the same one your Workbench connection uses)
  2. .env contains MYSQL_HOST, MYSQL_PORT, MYSQL_USER and MYSQL_PASSWORD (a user that may create databases, e.g. root)
After it ran, press the refresh icon in the Workbench Schemas panel: company_db is there.

No LLM needed.   Run:  python PART3_MySQL_Workbench/part3_task1_create_mysql_database.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

import db


def main():
    print("=" * 70)
    print("PART 3 - TASK 1: CREATE THE MYSQL (WORKBENCH) DATABASE")
    print("=" * 70)
    print(f"\nServer   : {config.MYSQL_HOST}:{config.MYSQL_PORT}   user: {config.MYSQL_USER}   database: {config.MYSQL_DATABASE}")
    try:
        db.check_mysql(need_database=False)
        print("Server   : reachable, login accepted")
        db.create_mysql_database()
        print(f"Database : '{config.MYSQL_DATABASE}' created (or already existed)")
        engine = db.mysql_engine()
        db.create_mysql_schema(engine)
        db.insert_mysql_data(engine)
    except db.MySQLNotReady as error:
        print("\n" + str(error))
        sys.exit(1)
    except SQLAlchemyError as error:
        print("\n" + db.explain_mysql_error(error))
        sys.exit(1)

    with engine.connect() as conn:
        tables = [r[0] for r in conn.execute(text("SHOW TABLES"))]
        departments = conn.execute(text("SELECT COUNT(*) FROM departments")).scalar()
        projects = conn.execute(text("SELECT COUNT(*) FROM projects")).scalar()
        print(f"Tables   : {tables}")
        print(f"Rows     : departments = {departments}, projects = {projects}")
        print("\ndepartments:")
        for row in conn.execute(text("SELECT dept_id, name, location, annual_budget, head_of_department FROM departments ORDER BY dept_id")):
            print("  ", tuple(row))
    ok = sorted(tables) == ["departments", "projects"] and departments == len(config.DEPARTMENTS) and projects == len(config.PROJECTS)
    print(f"\n{'PASS' if ok else 'FAIL'}: the database company_db holds the tables departments and projects with all rows.")
    print("In MySQL Workbench: refresh the Schemas panel and run  SELECT * FROM company_db.departments;  to see the same data.")
    print("Next: part3_task2 connects to this database from code.")


if __name__ == "__main__":
    main()
