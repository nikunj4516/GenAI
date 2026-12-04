"""Custom tools (Task 3) and the custom toolkit (Task 4).

Tools: company_policy_lookup, employee_database_query, current_datetime, document_search.
All of them take ONE simple input, so they work with both tool calling and the text-based
ReAct agent. They never raise: problems are returned as readable text so the agent can recover.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import BaseTool, BaseToolkit, tool

from app import config
from app.documents import DocumentLoadError, search_documents

# --------------------------------------------------------------------------- #
# 1. company_policy_lookup  (mock data)
# --------------------------------------------------------------------------- #
POLICIES: dict[str, dict] = {
    "remote_work": {
        "keywords": ["remote", "work from home", "wfh", "hybrid", "home office"],
        "text": "Remote work: employees may work remotely up to 3 days per week with manager approval. "
                "Core team days in the office are Tuesday and Wednesday.",
    },
    "annual_leave": {
        "keywords": ["annual leave", "vacation", "holiday", "paid leave", "time off", "pto", "days off"],
        "text": "Annual leave: 24 paid days per calendar year. Up to 5 unused days can be carried over "
                "to the next year. Requests need manager approval at least 2 weeks ahead.",
    },
    "sick_leave": {
        "keywords": ["sick", "illness", "medical leave", "unwell"],
        "text": "Sick leave: 10 paid sick days per year. A doctor's note is required for absences "
                "longer than 2 consecutive days.",
    },
    "expense_reimbursement": {
        "keywords": ["expense", "reimburse", "receipt", "claim", "refund"],
        "text": "Expenses: submit claims within 30 days. Receipts are required for any expense above "
                "$25. Reimbursement is paid with the next monthly payroll.",
    },
    "travel": {
        "keywords": ["travel", "flight", "hotel", "business trip", "per diem"],
        "text": "Business travel: all trips need written pre-approval. Economy class for flights under "
                "6 hours. The daily meal allowance (per diem) is $50.",
    },
    "working_hours": {
        "keywords": ["working hours", "work hours", "core hours", "office hours", "timing", "schedule", "shift"],
        "text": "Working hours: Monday to Friday, 40 hours per week. Core hours are 10:00 to 16:00; "
                "start and end times are flexible outside the core hours.",
    },
    "data_security": {
        "keywords": ["security", "password", "mfa", "laptop", "encrypt", "data protection", "phishing", "incident"],
        "text": "Data security: laptops must be encrypted, multi-factor authentication (MFA) is mandatory, "
                "and security incidents must be reported to the IT security team within 24 hours.",
    },
    "dress_code": {
        "keywords": ["dress", "attire", "clothing", "uniform"],
        "text": "Dress code: business casual in the office; smart casual on Fridays. Client meetings "
                "require business attire.",
    },
}


@tool
def company_policy_lookup(query: str) -> str:
    """Returns company policy information (mock data). Use it for questions about remote work,
    annual leave, sick leave, expenses, travel, working hours, data security or dress code.
    Input: a short topic or question, for example 'remote work' or 'how many vacation days'."""
    text = (query or "").strip().lower()
    if not text:
        return "Please provide a policy topic. Available topics: " + ", ".join(t.replace("_", " ") for t in POLICIES) + "."

    matches = []
    for topic, entry in POLICIES.items():
        score = sum(1 for kw in entry["keywords"] if kw in text)
        if topic.replace("_", " ") in text:
            score += 3  # the topic name itself is the strongest signal
        if score:
            matches.append((score, topic))
    if not matches and "leave" in text:  # a bare "leave" question: both leave policies are relevant
        matches = [(1, "annual_leave"), (1, "sick_leave")]
    if not matches:
        return (f"No policy found for '{query}'. Available topics: "
                + ", ".join(t.replace("_", " ") for t in POLICIES) + ".")
    matches.sort(key=lambda m: m[0], reverse=True)
    return "\n".join(POLICIES[topic]["text"] for _, topic in matches[:3])


# --------------------------------------------------------------------------- #
# 2. employee_database_query  (read-only SQL on an in-memory SQLite database)
# --------------------------------------------------------------------------- #
_EMPLOYEES = [
    (1, "Aarav Mehta", "Engineering", "Backend Engineer", "Bengaluru", 5, 95000),
    (2, "Priya Shah", "Engineering", "ML Engineer", "Pune", 3, 105000),
    (3, "Rohan Patel", "Engineering", "DevOps Engineer", "Vadodara", 7, 98000),
    (4, "Isha Verma", "Engineering", "Engineering Manager", "Bengaluru", 9, 135000),
    (5, "Neha Kapoor", "Sales", "Sales Executive", "Mumbai", 2, 62000),
    (6, "Karan Singh", "Sales", "Sales Manager", "Delhi", 8, 91000),
    (7, "Meera Iyer", "Sales", "Account Executive", "Chennai", 4, 70000),
    (8, "Sanjay Rao", "HR", "HR Manager", "Hyderabad", 10, 88000),
    (9, "Divya Nair", "HR", "Recruiter", "Kochi", 1, 52000),
    (10, "Vikram Joshi", "Finance", "Financial Analyst", "Ahmedabad", 6, 76000),
]
_MAX_ROWS = 25
_db: sqlite3.Connection | None = None
_db_lock = threading.Lock()


def get_database() -> sqlite3.Connection:
    """Create the mock employee database once; it is read-only afterwards."""
    global _db
    with _db_lock:
        if _db is None:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.execute(
                "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, department TEXT, role TEXT, "
                "city TEXT, years_at_company INTEGER, salary_usd INTEGER)"
            )
            conn.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)", _EMPLOYEES)
            conn.commit()
            conn.execute("PRAGMA query_only = ON")  # no writes possible from now on
            _db = conn
        return _db


@tool
def employee_database_query(sql_query: str) -> str:
    """Runs a read-only SQL SELECT on the employee database (mock data) and returns the rows.
    Table: employees(id, name, department, role, city, years_at_company, salary_usd).
    Departments: Engineering, Sales, HR, Finance.
    Input: ONE SQL SELECT statement, e.g. "SELECT name, role FROM employees WHERE department = 'Engineering'"
    or "SELECT COUNT(*) FROM employees WHERE department = 'Sales'"."""
    sql = (sql_query or "").strip().strip("`").strip()
    if sql.lower().startswith("sql"):
        sql = sql[3:].strip()
    sql = sql.rstrip(";").strip()
    if not sql:
        return "Error: provide a SQL SELECT statement."
    if not re.match(r"(?is)^select\b", sql) or ";" in sql:
        return "Error: only a single SELECT statement is allowed (read-only database)."
    try:
        cursor = get_database().execute(sql)
        rows = cursor.fetchmany(_MAX_ROWS + 1)
        columns = [d[0] for d in cursor.description or []]
    except sqlite3.Error as exc:
        return (f"SQL error: {exc}. Table 'employees' has columns: id, name, department, role, city, "
                "years_at_company, salary_usd.")
    if not rows:
        return "(no rows)"
    lines = [" | ".join(f"{c}={v}" for c, v in zip(columns, row)) for row in rows[:_MAX_ROWS]]
    if len(rows) > _MAX_ROWS:
        lines.append(f"... (showing the first {_MAX_ROWS} rows)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 3. current_datetime
# --------------------------------------------------------------------------- #
_TZ_ALIASES = {
    "utc": "UTC", "gmt": "UTC", "ist": "Asia/Kolkata", "india": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata", "tokyo": "Asia/Tokyo", "japan": "Asia/Tokyo", "jst": "Asia/Tokyo",
    "london": "Europe/London", "uk": "Europe/London", "paris": "Europe/Paris", "berlin": "Europe/Berlin",
    "new york": "America/New_York", "est": "America/New_York", "pst": "America/Los_Angeles",
    "los angeles": "America/Los_Angeles", "sydney": "Australia/Sydney", "dubai": "Asia/Dubai",
    "singapore": "Asia/Singapore",
}


@tool
def current_datetime(timezone: str = "UTC") -> str:
    """Returns the current date, weekday and time. Use it for any question about today's date,
    the current time or the day of the week.
    Input: a timezone name such as 'UTC', 'Asia/Kolkata', 'Asia/Tokyo' or a city like 'London'.
    Leave empty for the default timezone."""
    name = (timezone or "").strip() or config.DEFAULT_TIMEZONE
    name = _TZ_ALIASES.get(name.lower(), name)
    try:
        now = datetime.now(ZoneInfo(name))
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return (f"Error: unknown timezone '{timezone}'. Use a name like 'UTC', 'Asia/Kolkata', "
                "'Asia/Tokyo' or 'America/New_York'.")
    return now.strftime(f"%A, %Y-%m-%d %H:%M:%S ({name}, UTC%z)")


# --------------------------------------------------------------------------- #
# 4. document_search  (BM25 over the company documents)
# --------------------------------------------------------------------------- #
@tool
def document_search(query: str) -> str:
    """Searches the company documents (product FAQ, IT support guide, onboarding handbook) and
    returns the most relevant passages with their source file. Use it for product, IT help,
    onboarding or other company-information questions that are not simple policies.
    Input: a few keywords or a short question, e.g. 'reset password VPN'."""
    try:
        docs = search_documents(query)
    except DocumentLoadError as exc:
        return f"Error: the document store is unavailable ({exc})."
    if not docs:
        return f"No relevant passages found for '{query}'."
    parts = []
    for i, doc in enumerate(docs, start=1):
        text = " ".join(doc.page_content.split())[:600]
        parts.append(f"[{i}] (source: {doc.metadata.get('source', 'unknown')}) {text}")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Toolkit (Task 4)
# --------------------------------------------------------------------------- #
class CompanyToolkit(BaseToolkit):
    """Groups the company tools so they can be handed to an agent with one call."""

    include_documents: bool = True

    def get_tools(self) -> list[BaseTool]:
        tools: list[BaseTool] = [company_policy_lookup, employee_database_query, current_datetime]
        if self.include_documents:
            tools.append(document_search)
        return tools
