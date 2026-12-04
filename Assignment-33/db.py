"""
db.py - everything about the two databases (SQLAlchemy only, no hard-coded questions or answers).

SQLite  (Part 1-2)   company.db   tables employees, sales
MySQL   (Part 3)     company_db   tables departments, projects      (the server that MySQL Workbench connects to)

    sqlite_engine(read_only)   mysql_engine(read_only)     SQLAlchemy engines
    sqlite_uri()  mysql_uri()                              connection URLs
    create_sqlite_schema() / insert_sqlite_data()          Task 1 / Task 2
    create_mysql_database() / create_mysql_schema() / insert_mysql_data()      Part 3
    check_mysql()                                          clear error messages when MySQL is not ready
    ground_truth()                                         expected answers, computed with SQLAlchemy ONLY to verify the
                                                           agent's answers in Task 7 (the agent never sees them)

Read-only engines are the safety net of the agent: even if the LLM writes an INSERT / UPDATE / DELETE / DROP, the
database itself refuses it (SQLite opened with mode=ro, MySQL session set to READ ONLY).
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import OperationalError, SQLAlchemyError


class MySQLNotReady(Exception):
    """The MySQL server / database cannot be used; the message says how to fix it."""


# ------------------------------------------------------------------ SQLite
def sqlite_uri(read_only=False):
    if read_only:
        return f"sqlite:///file:{config.SQLITE_FILE}?mode=ro&uri=true"
    return f"sqlite:///{config.SQLITE_FILE}"


def sqlite_engine(read_only=False):
    if read_only and not os.path.exists(config.SQLITE_FILE):
        raise FileNotFoundError("company.db does not exist yet. Run Task 1 and Task 2 first "
                                "(python PART1_SQLite_Database/task1_create_database.py).")
    return create_engine(sqlite_uri(read_only))


SQLITE_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS employees (
           id INTEGER PRIMARY KEY,
           name TEXT,
           department TEXT,
           salary INTEGER
       )""",
    """CREATE TABLE IF NOT EXISTS sales (
           sale_id INTEGER PRIMARY KEY,
           employee_id INTEGER,
           amount INTEGER,
           sale_date TEXT
       )""",
]


def create_sqlite_schema(engine):
    with engine.begin() as conn:
        for statement in SQLITE_SCHEMA:
            conn.execute(text(statement))


def insert_sqlite_data(engine):
    """Replace the content of both tables with the mock data (safe to run again)."""
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM sales"))
        conn.execute(text("DELETE FROM employees"))
        conn.execute(text("INSERT INTO employees (id, name, department, salary) VALUES (:id, :name, :department, :salary)"),
                     [dict(id=i, name=n, department=d, salary=s) for i, n, d, s in config.EMPLOYEES])
        conn.execute(text("INSERT INTO sales (sale_id, employee_id, amount, sale_date) VALUES (:sale_id, :employee_id, :amount, :sale_date)"),
                     [dict(sale_id=i, employee_id=e, amount=a, sale_date=d) for i, e, a, d in config.SALES])


# ------------------------------------------------------------------ MySQL
def mysql_url(with_database=True):
    """SQLAlchemy URL of the MySQL server (pymysql driver). MYSQL_URI in .env overrides the single settings."""
    if config.MYSQL_URI:
        full = make_url(config.MYSQL_URI)
        return full if with_database else full.set(database=None)
    return URL.create("mysql+pymysql", username=config.MYSQL_USER, password=config.MYSQL_PASSWORD or None,
                      host=config.MYSQL_HOST, port=config.MYSQL_PORT,
                      database=config.MYSQL_DATABASE if with_database else None)


def mysql_uri(with_database=True):
    """The URL as a string (password included: only used in code, never printed in full)."""
    return mysql_url(with_database).render_as_string(hide_password=False)


def mysql_uri_masked(with_database=True):
    return mysql_url(with_database).render_as_string(hide_password=True)


def mysql_engine(with_database=True, read_only=False):
    engine = create_engine(mysql_url(with_database), pool_pre_ping=True, connect_args={"connect_timeout": 5})
    if read_only and engine.dialect.name == "mysql":
        @event.listens_for(engine, "connect")
        def _read_only(dbapi_connection, _record):
            cursor = dbapi_connection.cursor()
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
            cursor.close()
    return engine


MYSQL_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS departments (
           dept_id INT PRIMARY KEY,
           name VARCHAR(50),
           location VARCHAR(50),
           annual_budget INT,
           head_of_department VARCHAR(50)
       )""",
    """CREATE TABLE IF NOT EXISTS projects (
           project_id INT PRIMARY KEY,
           project_name VARCHAR(100),
           department VARCHAR(50),
           budget INT,
           status VARCHAR(20)
       )""",
]


def explain_mysql_error(error):
    """A short, actionable message for the usual MySQL connection problems."""
    code = None
    try:
        code = error.orig.args[0]
    except Exception:
        pass
    where = f"{config.MYSQL_HOST}:{config.MYSQL_PORT}"
    if code in (2003, 2002, 2006, 2013) or "Can't connect" in str(error):
        return (f"Cannot reach the MySQL server at {where}.\n"
                "  -> Start MySQL (in MySQL Workbench open your connection; the server must show as running),\n"
                "     and check MYSQL_HOST / MYSQL_PORT in .env.")
    if code in (1045, 1698):
        return (f"MySQL refused the login for user '{config.MYSQL_USER}' (wrong user or password).\n"
                "  -> Use the same user and password as your Workbench connection: MYSQL_USER / MYSQL_PASSWORD in .env.")
    if code == 1049:
        return (f"The MySQL database '{config.MYSQL_DATABASE}' does not exist yet.\n"
                "  -> Run  python PART3_MySQL_Workbench/part3_task1_create_mysql_database.py  "
                "(or run setup_mysql.sql in Workbench).")
    return f"MySQL error: {str(error)[:250]}"


def check_mysql(need_database=True):
    """Return None when the MySQL database is usable, raise MySQLNotReady with instructions otherwise."""
    try:
        import pymysql  # noqa: F401
    except ImportError:
        if config.MYSQL_URI is None or config.MYSQL_URI.startswith("mysql"):
            raise MySQLNotReady("The MySQL driver is not installed.\n  -> Run:  pip install pymysql cryptography")
    try:
        with mysql_engine(with_database=need_database).connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as error:
        raise MySQLNotReady(explain_mysql_error(error))
    except SQLAlchemyError as error:
        raise MySQLNotReady(f"MySQL error: {str(error)[:250]}")


def mysql_available():
    """(True, '') or (False, reason): is the company_db database ready for the agent?"""
    try:
        check_mysql()
        return True, ""
    except MySQLNotReady as error:
        return False, str(error)


def create_mysql_database():
    """CREATE DATABASE (needs a MySQL user that may create databases, for example root)."""
    name = config.MYSQL_DATABASE
    if not name.replace("_", "").isalnum():
        raise ValueError("MYSQL_DATABASE may only contain letters, digits and underscores.")
    engine = mysql_engine(with_database=False)
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{name}` CHARACTER SET utf8mb4"))


def create_mysql_schema(engine):
    with engine.begin() as conn:
        for statement in MYSQL_SCHEMA:
            conn.execute(text(statement))


def insert_mysql_data(engine):
    """Replace the content of both tables with the mock data (safe to run again)."""
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM projects"))
        conn.execute(text("DELETE FROM departments"))
        conn.execute(text("INSERT INTO departments (dept_id, name, location, annual_budget, head_of_department) "
                          "VALUES (:dept_id, :name, :location, :annual_budget, :head)"),
                     [dict(dept_id=i, name=n, location=l, annual_budget=b, head=h) for i, n, l, b, h in config.DEPARTMENTS])
        conn.execute(text("INSERT INTO projects (project_id, project_name, department, budget, status) "
                          "VALUES (:project_id, :project_name, :department, :budget, :status)"),
                     [dict(project_id=i, project_name=n, department=d, budget=b, status=s) for i, n, d, b, s in config.PROJECTS])


# ------------------------------------------------------------------ verification helper (NOT used by the agent)
def ground_truth():
    """Expected answers computed with plain SQLAlchemy, used only to CHECK the agent's answers in Task 7."""
    with sqlite_engine(read_only=True).connect() as conn:
        per_department = {d: c for d, c in conn.execute(text("SELECT department, COUNT(*) FROM employees GROUP BY department"))}
        top = conn.execute(text("SELECT name, salary, department FROM employees ORDER BY salary DESC LIMIT 1")).one()
        total_sales = conn.execute(text("SELECT SUM(amount) FROM sales")).scalar()
        avg = {d: round(float(a)) for d, a in conn.execute(text("SELECT department, AVG(salary) FROM employees GROUP BY department"))}
    return {"per_department": per_department, "top_name": top[0], "top_salary": top[1], "top_department": top[2],
            "total_sales": total_sales, "avg_salary": avg}


def mysql_truth():
    """Expected answers for the MySQL / cross-database questions of Task 7 (verification only, the agent never sees them)."""
    with mysql_engine().connect() as conn:
        name, budget = conn.execute(text("SELECT name, annual_budget FROM departments ORDER BY annual_budget DESC LIMIT 1")).one()
        in_progress = conn.execute(text("SELECT COUNT(*) FROM projects WHERE status = 'In Progress'")).scalar()
        locations = {n: l for n, l in conn.execute(text("SELECT name, location FROM departments"))}
    top_department = ground_truth()["top_department"]
    return {"top_budget_department": name, "top_budget": budget, "in_progress": in_progress,
            "top_earner_department": top_department, "top_earner_location": locations.get(top_department)}
