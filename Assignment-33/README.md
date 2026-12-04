# GenAI Assignment 33 – Chat with SQL Database using LangChain

An **AI Data Assistant** for people who do not know SQL: an LLM agent that understands a question in plain English,
**writes the SQL itself**, runs it safely and answers from the result. It talks to **two databases**: a **SQLite** file
(`company.db`) and a **MySQL** database (`company_db`, the one you see in **MySQL Workbench**).
Built only with LangChain, SQLAlchemy, SQLite and MySQL/Workbench. **No SQL is hard-coded for any answer.**

## Folder structure

```
GenAI_Task(33)Nikunj/
├── PART1_SQLite_Database/
│   ├── task1_create_database.py             Task 1  – company.db with tables employees and sales
│   └── task2_insert_sample_data.py          Task 2  – 12 employees, 15 sales + verification queries
├── PART2_LangChain_Database_Engine/
│   ├── task3_sqlalchemy_engine.py           Task 3  – SQLAlchemy engine, table names
│   └── task4_langchain_sqldatabase.py       Task 4  – SQLDatabase.from_uri("sqlite:///company.db"), schema info
├── PART3_MySQL_Workbench/
│   ├── part3_task1_create_mysql_database.py Part 3  – create database company_db (+ tables, data) in MySQL
│   └── part3_task2_connect_mysql.py         Part 3  – connect with SQLAlchemy + LangChain SQLDatabase
├── PART4_SQL_Toolkit_Agent/
│   ├── task5_sql_toolkit.py                 Task 5  – SQLDatabaseToolkit and its tools
│   ├── task6_sql_agent.py                   Task 6  – SQL agent (verbose), works with SQLite and MySQL
│   └── task7_chat_with_sql.py               Task 7  – the 4 required questions + verification (+ MySQL questions)
├── PART5_Agent_Safety/
│   └── task8_ambiguous_queries.py           Task 8  – ambiguous, data-changing and unrelated questions
├── PART6_Observations_Insights/observations_insights.md       written answers
├── company.db                               created by Tasks 1-2 (included, can be recreated)
├── setup_mysql.sql                          the same MySQL setup as a script for MySQL Workbench
├── config.py  models.py  db.py  agent.py    shared code (settings + mock data, LLM, databases, toolkit/agent)
├── run_all.py        runs everything in order
├── requirements.txt  .env.example  .gitignore
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in: OPENAI_API_KEY (or another provider) and the MySQL password
```
Everything secret lives only in `.env` (ignored by Git) and is never printed (the MySQL URL is shown with the password hidden).

**LLM** (`LLM_PROVIDER` in `.env`): `openai` (default, model `gpt-6-luna`, change with `OPENAI_CHAT_MODEL`), `groq`
(`GROQ_API_KEY`) or `ollama` (free; the agent needs a model with **tool calling**, e.g. `ollama pull llama3.1`).

### MySQL Workbench (Part 3)
1. Install **MySQL Server** and **MySQL Workbench**; open Workbench and your local connection (usually `localhost:3306`, user `root`).
2. Put the same host, port, user and password in `.env` (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`).
3. Create the database – **either** in Workbench: *File → Open SQL Script → `setup_mysql.sql` → Execute (lightning bolt)*,
   **or** from code: `python PART3_MySQL_Workbench/part3_task1_create_mysql_database.py`.
4. In Workbench press refresh in the *Schemas* panel: `company_db` with `departments` and `projects` is there. Then run
   `python PART3_MySQL_Workbench/part3_task2_connect_mysql.py` to connect from code.

If MySQL is not running, everything else still works: the agent simply uses SQLite only and tells you MySQL is missing.

## Running

```bash
python run_all.py                                              # all tasks in order
python PART1_SQLite_Database/task1_create_database.py          # or any single task (Tasks 1-4 need no LLM)
python PART4_SQL_Toolkit_Agent/task7_chat_with_sql.py --interactive    # ask your own questions
```
Run Tasks 1 and 2 first (they create `company.db`).

## The databases

| Database | Tables | Content |
|---|---|---|
| **SQLite** `company.db` | `employees(id, name, department, salary)`, `sales(sale_id, employee_id, amount, sale_date)` | 12 employees in 5 departments, 15 sales |
| **MySQL** `company_db` | `departments(dept_id, name, location, annual_budget, head_of_department)`, `projects(project_id, project_name, department, budget, status)` | 5 departments, 10 projects |

The MySQL tables hold *different* data on purpose, so that you can see which database the agent used, and so that a
question like "In which city is the department of the highest-paid employee located?" needs **both** databases
(employee in SQLite, location in MySQL). To store the same employees/sales in MySQL too, add the tables to `db.MYSQL_SCHEMA`.

## How the agent works

`SQLDatabaseToolkit` gives each database four tools: *list tables*, *get table info (schema)*, *run query*, *check query*.
`agent.py` combines the toolkits of both databases (tool names get a `sqlite_` / `mysql_` prefix) and creates the agent with
`create_sql_agent(..., agent_type="tool-calling", verbose=True)`. The **LLM chooses the tools by itself**: list tables →
read schema → write SQL → run → read result (or fix an error) → answer. `verbose=True` prints each step and the generated SQL;
every task also prints a summary of the tools used and the SQL generated.

**Safety (Task 8):** (1) the system prompt forbids data changes, asks for clarification when a question is ambiguous and
says to answer only from tool results; (2) the connections are **read-only** (SQLite `mode=ro`, MySQL `SET SESSION TRANSACTION READ ONLY`),
so even a model that ignores the prompt cannot change data – Task 8 proves it by comparing all tables before and after;
(3) result limit (`top_k = 10`) and a step limit.

## Tasks

| Task | What it does |
|---|---|
| 1 | Creates `company.db` and both tables with the exact columns; prints the column types. |
| 2 | Inserts 12 + 15 rows and verifies them: counts, content equals the inserted data, no orphan sales, join, no NULLs. |
| 3 | SQLAlchemy engine for `company.db`; connection test; table names with `inspect()`. |
| 4 | `SQLDatabase.from_uri("sqlite:///company.db")`; available tables and schema information. |
| Part 3 | Creates `company_db` in MySQL (also `setup_mysql.sql` for Workbench) and connects to it from code, with a read-only demo. |
| 5 | `SQLDatabaseToolkit(db, llm)`; lists the built-in tools and runs each one directly. |
| 6 | `create_sql_agent` (verbose); automatic tool choice; one question for SQLite and one for MySQL. |
| 7 | The 4 required questions; checks that the SQL was generated by the agent and that the answer equals the figures computed independently with SQLAlchemy (used only for checking). Part B: MySQL and cross-database questions. |
| 8 | Ambiguous questions (clarification), write requests (blocked, data unchanged), an unrelated question. |
| Observations | Three short answers in `observations_insights.md`. |

## Testing notes (honest)

Tested end to end in a sandbox **without a real LLM key**, with a **real SQLite database and a real MariaDB server**
(MariaDB is MySQL-compatible; it is not Oracle's MySQL or the Workbench program itself, so the MySQL parts use the same
driver, SQL dialect and URL as MySQL, but I could not click through Workbench). The LLM was a small local stand-in that
plays the model (it decides the tool calls and writes the SQL), so the following **was verified**: database creation and
verification, SQLAlchemy and `SQLDatabase`, the MySQL create/connect code and its error messages (wrong password, server
down, missing database), the toolkit, the agent loop with `create_sql_agent` through OpenAI (Responses and chat APIs) and
Groq clients, multi-database tool selection, the read-only guards, and the Task 7/8 checks. It **was not verified**: how a
real LLM writes SQL, phrases answers or handles ambiguity, and the Ollama path. The "19/19 checks passed" I saw therefore proves the
wiring, not model quality. With a real model a Task 7 check may FAIL because of different wording: read the printed answer.

## Troubleshooting

- **OPENAI_API_KEY is not set** → create `.env` from `.env.example` (or use `LLM_PROVIDER=ollama`/`groq`).
- **company.db does not exist** → run Task 1 and Task 2 first.
- **Cannot reach the MySQL server** → start MySQL (Workbench → your connection), check `MYSQL_HOST` / `MYSQL_PORT`.
- **MySQL refused the login** → use the same user and password as in Workbench (`MYSQL_USER`, `MYSQL_PASSWORD`).
- **Database 'company_db' does not exist** → run `setup_mysql.sql` in Workbench or Part 3 task 1.
- **No module named pymysql** → `pip install pymysql cryptography`.
- **Ollama: "does not support tools"** → use a tool-calling model: `ollama pull llama3.1`, `OLLAMA_MODEL=llama3.1`.
- **Model not found / temperature error** → set `OPENAI_CHAT_MODEL`; leave `OPENAI_TEMPERATURE` empty.
