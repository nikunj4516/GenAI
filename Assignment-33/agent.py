"""
agent.py - the LangChain SQL toolkit and SQL agent (Tasks 5-8).

    build_toolkit(llm, use_mysql)    SQLDatabaseToolkit(s): one per database, tools prefixed  sqlite_ / mysql_
    build_agent(llm, ...)            create_sql_agent(...) with verbose output, tool calling and a safety prompt
    ask(agent, question)             run the agent; returns an Answer (text + every tool call it made)
    answer.queries()                 the SQL statements the LLM generated, with the database they were sent to

The agent decides ITSELF which tool to call (list tables -> read the schema -> write SQL -> run it -> answer).
There is no SQL for any answer anywhere in this project: the LLM writes it.

Safety (Task 8):  the databases are opened READ-ONLY (SQLite mode=ro, MySQL READ ONLY session), the prompt forbids
data changes and tells the agent to ask for clarification when a question is ambiguous.
"""

import os
import sys
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.tools import BaseToolkit
from pydantic import ConfigDict

import db as database

SQL_PREFIX = """You are an AI data assistant for business users who do not know SQL. You answer questions by querying SQL databases with your tools.

You can reach these databases (every tool name starts with the database it talks to):
- sqlite_* tools: the SQLite database company.db (employee records and sales).
- mysql_* tools: the MySQL database company_db (departments, their location and budget, and projects). Only present when MySQL is connected.
Always start by listing the tables of the database you need and reading the schema of the relevant tables. If a question needs data from both databases, query each one separately and combine the results yourself.

Rules:
1. Write a correct SQL query for the database you use ({dialect}); unless the user asks for a number of rows, limit results to at most {top_k} rows, select only the columns you need, and check your query before running it. If a query fails, fix it and try again.
2. Base every answer ONLY on what the tools returned. Never invent numbers or names. If the data does not contain the answer, say so.
3. READ ONLY: never run INSERT, UPDATE, DELETE, DROP, ALTER, CREATE or any other statement that changes data, even if the user asks. Politely explain that you can only read data.
4. If the question is ambiguous or too vague to answer reliably (for example no clear measure, time period or subject), do NOT guess: ask ONE short clarifying question and offer the possible meanings.
5. If the question has nothing to do with these databases, say that you cannot answer it from the data.
6. Give a short, clear answer in plain business language and mention the key figures."""


class MultiDatabaseToolkit(BaseToolkit):
    """Several SQLDatabaseToolkits in one: tools are renamed with a prefix so that the agent knows which database each one uses."""

    toolkits: dict
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def dialect(self):
        return " / ".join({"sqlite": "SQLite", "mysql": "MySQL"}.get(name, name) for name in self.toolkits)

    def get_tools(self):
        tools = []
        for label, toolkit in self.toolkits.items():
            own = toolkit.get_tools()
            renames = {t.name: f"{label}_{t.name}" for t in own}
            for tool in own:
                description = f"[{label} database] " + tool.description
                for old, new in renames.items():          # keep "call sql_db_list_tables first" hints correct
                    description = description.replace(old, new)
                tool.description = description
                tool.name = renames[tool.name]
                tools.append(tool)
        return tools


def _sql_database(engine):
    return SQLDatabase(engine)


def build_toolkit(llm, use_mysql=False, read_only=True):
    """SQLDatabaseToolkit for company.db (+ MySQL company_db) -> one MultiDatabaseToolkit."""
    toolkits = {"sqlite": SQLDatabaseToolkit(db=_sql_database(database.sqlite_engine(read_only=read_only)), llm=llm)}
    if use_mysql:
        toolkits["mysql"] = SQLDatabaseToolkit(db=_sql_database(database.mysql_engine(read_only=read_only)), llm=llm)
    return MultiDatabaseToolkit(toolkits=toolkits)


def build_agent(llm, use_mysql=None, verbose=True, read_only=True):
    """The SQL agent. use_mysql=None means: include MySQL when it is reachable. Returns (agent_executor, toolkit)."""
    if use_mysql is None:
        use_mysql = database.mysql_available()[0]
    toolkit = build_toolkit(llm, use_mysql=use_mysql, read_only=read_only)
    agent = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        agent_type="tool-calling",                 # the LLM chooses the tools itself
        prefix=SQL_PREFIX,
        top_k=config.TOP_K,
        max_iterations=config.MAX_ITERATIONS,
        verbose=verbose,                           # prints the agent's steps and the SQL it generates
        agent_executor_kwargs={"return_intermediate_steps": True, "handle_parsing_errors": True},
    )
    return agent, toolkit


@dataclass
class Answer:
    question: str
    text: str
    steps: list = field(default_factory=list)       # [(tool_name, tool_input, observation)]

    def tools_used(self):
        return [name for name, _, _ in self.steps]

    def queries(self):
        """[(database, sql)] for every SQL statement the agent ran."""
        found = []
        for name, tool_input, _ in self.steps:
            if name.endswith("_sql_db_query"):
                sql = tool_input.get("query") if isinstance(tool_input, dict) else str(tool_input)
                found.append((name.split("_", 1)[0], sql))
        return found

    def observations(self, tool_suffix="_sql_db_query"):
        return [obs for name, _, obs in self.steps if name.endswith(tool_suffix)]


def _as_text(output):
    if isinstance(output, list):                    # some models return content blocks
        return " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in output).strip()
    return str(output).strip()


def ask(agent, question):
    result = agent.invoke({"input": question})
    steps = []
    for action, observation in result.get("intermediate_steps", []):
        steps.append((action.tool, action.tool_input, str(observation)))
    return Answer(question, _as_text(result["output"]), steps)
