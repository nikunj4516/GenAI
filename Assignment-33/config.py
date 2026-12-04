"""
config.py - shared settings and the mock company data used by every task file.

Values come from a local ".env" file (copy ".env.example" to ".env"). Real environment variables win.
"""

import os
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore")


def _load_env_file(path):
    """Tiny .env reader: KEY=VALUE lines."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(os.path.join(ROOT, ".env"))

# ------------------------------------------------------------------ LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()          # openai | ollama | groq
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_TEMPERATURE = os.getenv("OPENAI_TEMPERATURE", "").strip() or None      # not sent unless set
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")                          # must support tool calling
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_BASE = os.getenv("GROQ_API_BASE") or None                            # only for tests / proxies

# ------------------------------------------------------------------ databases
SQLITE_FILE = os.path.join(ROOT, "company.db")                                # Part 1: SQLite database file
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "company_db")
MYSQL_URI = os.getenv("MYSQL_URI") or None                                    # optional full SQLAlchemy URL

TOP_K = 10                                                                    # the agent limits its queries to this many rows
MAX_ITERATIONS = 12                                                           # agent steps before it stops

# ------------------------------------------------------------------ mock data: SQLite company.db (Part 1)
EMPLOYEES = [                      # (id, name, department, salary)
    (1, "Alice Johnson", "Engineering", 95000),
    (2, "Bob Smith", "Engineering", 85000),
    (3, "Carol Davis", "Engineering", 110000),
    (4, "David Wilson", "Sales", 70000),
    (5, "Eva Brown", "Sales", 72000),
    (6, "Frank Miller", "Sales", 68000),
    (7, "Grace Lee", "HR", 60000),
    (8, "Henry Clark", "HR", 62000),
    (9, "Irene Walker", "Marketing", 78000),
    (10, "Jack Turner", "Marketing", 74000),
    (11, "Karen Hall", "Finance", 88000),
    (12, "Leo Young", "Finance", 92000),
]
SALES = [                          # (sale_id, employee_id, amount, sale_date)
    (1, 4, 12000, "2025-01-15"),
    (2, 5, 15500, "2025-01-22"),
    (3, 6, 9800, "2025-02-03"),
    (4, 4, 14200, "2025-02-18"),
    (5, 5, 11000, "2025-03-05"),
    (6, 9, 7500, "2025-03-12"),
    (7, 6, 13300, "2025-03-27"),
    (8, 10, 6900, "2025-04-08"),
    (9, 4, 16800, "2025-04-21"),
    (10, 5, 12750, "2025-05-09"),
    (11, 9, 8200, "2025-05-30"),
    (12, 6, 10400, "2025-06-14"),
    (13, 10, 7100, "2025-06-25"),
    (14, 4, 18100, "2025-07-07"),
    (15, 5, 9600, "2025-07-19"),
]

# ------------------------------------------------------------------ mock data: MySQL company_db (Part 3)
DEPARTMENTS = [                    # (dept_id, name, location, annual_budget, head_of_department)
    (1, "Engineering", "Bengaluru", 5000000, "Carol Davis"),
    (2, "Sales", "Mumbai", 3000000, "Eva Brown"),
    (3, "HR", "Pune", 1200000, "Henry Clark"),
    (4, "Marketing", "Delhi", 2500000, "Irene Walker"),
    (5, "Finance", "Mumbai", 1800000, "Leo Young"),
]
PROJECTS = [                       # (project_id, project_name, department, budget, status)
    (1, "Mobile App Rebuild", "Engineering", 900000, "In Progress"),
    (2, "Cloud Migration", "Engineering", 1500000, "In Progress"),
    (3, "Data Platform", "Engineering", 1100000, "Planned"),
    (4, "Regional Expansion", "Sales", 700000, "In Progress"),
    (5, "CRM Upgrade", "Sales", 400000, "Completed"),
    (6, "Hiring Drive 2025", "HR", 250000, "Completed"),
    (7, "Employee Wellness", "HR", 150000, "Planned"),
    (8, "Brand Relaunch", "Marketing", 800000, "In Progress"),
    (9, "Annual Audit", "Finance", 300000, "Completed"),
    (10, "Budget Automation", "Finance", 450000, "Planned"),
]
