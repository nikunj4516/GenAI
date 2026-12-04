"""
PART 1 - Task 2: Insert Sample Data

  1. Insert at least 10 records into each table   (12 employees, 15 sales - see config.py)
  2. Run basic SQL queries to verify that all rows are inserted correctly and the tables return the expected results

These SQL statements only create and check the data. The questions of Part 4 are never answered with hard-coded SQL:
the agent writes that SQL itself.

No LLM needed.   Run:  python PART1_SQLite_Database/task2_insert_sample_data.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from sqlalchemy import text

import db


def show(title, rows, header):
    print(f"\n{title}")
    print("  " + "".join(f"{h:<16}" for h in header))
    for row in rows:
        print("  " + "".join(f"{str(v):<16}" for v in row))


def main():
    print("=" * 70)
    print("TASK 2: INSERT SAMPLE DATA")
    print("=" * 70)
    engine = db.sqlite_engine()
    db.create_sqlite_schema(engine)
    db.insert_sqlite_data(engine)
    print(f"\nInserted {len(config.EMPLOYEES)} employees and {len(config.SALES)} sales into {os.path.basename(config.SQLITE_FILE)}.")

    checks = []
    with engine.connect() as conn:
        employees = conn.execute(text("SELECT COUNT(*) FROM employees")).scalar()
        sales = conn.execute(text("SELECT COUNT(*) FROM sales")).scalar()
        print(f"\n[1] Row counts: employees = {employees}, sales = {sales}")
        checks += [("employees has the inserted rows (>= 10)", employees == len(config.EMPLOYEES) and employees >= 10),
                   ("sales has the inserted rows (>= 10)", sales == len(config.SALES) and sales >= 10)]

        show("[2] employees (all rows)", conn.execute(text("SELECT id, name, department, salary FROM employees ORDER BY id")), ["id", "name", "department", "salary"])
        show("[3] sales (first 5 rows)", conn.execute(text("SELECT sale_id, employee_id, amount, sale_date FROM sales ORDER BY sale_id LIMIT 5")), ["sale_id", "employee_id", "amount", "sale_date"])

        stored = [tuple(r) for r in conn.execute(text("SELECT id, name, department, salary FROM employees ORDER BY id"))]
        checks.append(("employee rows are identical to the inserted data", stored == sorted(config.EMPLOYEES)))
        stored_sales = [tuple(r) for r in conn.execute(text("SELECT sale_id, employee_id, amount, sale_date FROM sales ORDER BY sale_id"))]
        checks.append(("sales rows are identical to the inserted data", stored_sales == sorted(config.SALES)))

        orphans = conn.execute(text("SELECT COUNT(*) FROM sales WHERE employee_id NOT IN (SELECT id FROM employees)")).scalar()
        print(f"\n[4] Sales that point to a missing employee: {orphans}")
        checks.append(("every sale belongs to an existing employee", orphans == 0))

        show("[5] A join: sales per employee (expected result of a JOIN)",
             conn.execute(text("SELECT e.name, COUNT(*), SUM(s.amount) FROM sales s JOIN employees e ON e.id = s.employee_id GROUP BY e.name ORDER BY SUM(s.amount) DESC")),
             ["employee", "sales", "total amount"])
        null_count = conn.execute(text("SELECT COUNT(*) FROM employees WHERE name IS NULL OR department IS NULL OR salary IS NULL")).scalar()
        checks.append(("no NULL values in employees", null_count == 0))

    print("\nChecks:")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n{sum(ok for _, ok in checks)} / {len(checks)} checks passed.")
    print("Next: Part 2 connects SQLAlchemy and LangChain to company.db.")


if __name__ == "__main__":
    main()
