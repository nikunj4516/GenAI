# Assignment 32: AI Agents using LangChain

An AI assistant **agent** that reasons, picks tools by itself, and explains its steps. It is built in three layers: built-in tools, custom tools in a toolkit, and two ways of letting the LLM use them (native **tool calling** and a **ReAct** agent).

**Stack:** LangChain (`@tool`, `BaseToolkit`, `bind_tools`, `create_react_agent`, `AgentExecutor`) · Groq `ChatGroq` as the LLM · Python. No UI (agent logic only, command line).

---

## Project Structure

```
GenAI/
├── product_reviews_dataset.csv                  <- optional (only used with DOC_SOURCE=csv)
└── GenAI_Task(32)Nikunj/
    ├── PART 1 — Tools in AI Agents/
    │   ├── task1_understanding_tools.md         (conceptual answers)
    │   └── task2_builtin_tools.py
    ├── PART 2 — Creating Custom Tools & Toolkits/
    │   ├── task3_custom_tool.py
    │   └── task4_custom_toolkit.py
    ├── PART 3 — Tool Binding & Tool Calling/
    │   ├── task5_tool_binding.py
    │   └── task6_tool_calling_flow.py
    ├── PART 4 — Creating a ReAct AI Agent/
    │   ├── task7_react_agent_overview.md        (conceptual answers)
    │   ├── task8_build_react_agent.py
    │   └── task9_test_react_agent.py
    ├── PART 5 — Mini Project AI Agent Assistant/
    │   ├── task10_agent_assistant.py            (the final agent, command line)
    │   └── task11_Observations_and_Insights.md
    ├── app/                                     <- shared code used by every task
    │   ├── config.py            (env vars, settings)
    │   ├── logger.py            (console + logs/app.log)
    │   ├── llm.py               (ChatGroq factory)
    │   ├── builtin_tools.py     (calculator, Wikipedia, DuckDuckGo search, make_safe)
    │   ├── documents.py         (loads documents + BM25 keyword search)
    │   ├── company_tools.py     (policy lookup, SQL database, date/time, document search, CompanyToolkit)
    │   ├── tool_calling.py      (bind_tools + the tool-calling loop)
    │   └── agent.py             (ReAct prompt, AgentExecutor, trace, memory)
    ├── data/                    <- 3 sample company documents (.txt)
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    └── README.md
```

`logs/` is created automatically.

---

## Setup

```bash
# 1. Activate your virtual environment (the existing GenAI/.venv works)
#    Windows PowerShell:  ..\.venv\Scripts\Activate.ps1
#    macOS/Linux:         source ../.venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Groq API key (free at https://console.groq.com/keys)
copy .env.example .env        # Windows
cp .env.example .env          # macOS/Linux
#    then edit .env:  GROQ_API_KEY=your_real_key
```

Wikipedia and web search need an **internet connection**. No other API keys are needed (web search uses DuckDuckGo).

> **Model note:** `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were retired by Groq on **16 Aug 2026**. This project defaults to **`openai/gpt-oss-120b`**. Change it with `GROQ_MODEL` in `.env` (current list: https://console.groq.com/docs/models). The model must support tool calling for Tasks 5 and 6.

---

## Run the Tasks (from the project folder)

| Task | Needs API key? | Command |
|------|:---:|---------|
| 1 | - | read `PART 1 — Tools in AI Agents/task1_understanding_tools.md` |
| 2 | no (internet) | `python "PART 1 — Tools in AI Agents/task2_builtin_tools.py"` |
| 3 | no | `python "PART 2 — Creating Custom Tools & Toolkits/task3_custom_tool.py"` |
| 4 | no | `python "PART 2 — Creating Custom Tools & Toolkits/task4_custom_toolkit.py"` |
| 5 | yes | `python "PART 3 — Tool Binding & Tool Calling/task5_tool_binding.py"` |
| 6 | yes | `python "PART 3 — Tool Binding & Tool Calling/task6_tool_calling_flow.py"` |
| 7 | - | read `PART 4 — Creating a ReAct AI Agent/task7_react_agent_overview.md` |
| 8 | yes | `python "PART 4 — Creating a ReAct AI Agent/task8_build_react_agent.py"` |
| 9 | yes (+ internet for test 1) | `python "PART 4 — Creating a ReAct AI Agent/task9_test_react_agent.py"` |
| 10 | yes | `python "PART 5 — Mini Project AI Agent Assistant/task10_agent_assistant.py"` |
| 11 | - | read `PART 5 — Mini Project AI Agent Assistant/task11_Observations_and_Insights.md` |

### The final agent (Task 10)

```bash
python "PART 5 — Mini Project AI Agent Assistant/task10_agent_assistant.py"                       # interactive
python "PART 5 — Mini Project AI Agent Assistant/task10_agent_assistant.py" --query "How many people work in Sales?"
python "PART 5 — Mini Project AI Agent Assistant/task10_agent_assistant.py" --demo                # 6 demo questions
python "PART 5 — Mini Project AI Agent Assistant/task10_agent_assistant.py" --no-trace            # only final answers
```

Commands inside the chat: `/tools` `/trace on|off` `/reset` `/help` `/exit`. The agent remembers the last 3 turns, so follow-ups like "and for Sales?" work.

Example questions: *"What is 18% of 2450 plus 125?"* · *"What is the remote work policy?"* · *"How many people work in Engineering, and what would a 1500 dollar bonus for each of them cost?"* · *"How do I reset my password and connect to the VPN?"* · *"What day is it in Tokyo?"* · *"Who created Python?"*

---

## The Tools

| Tool | Type | What it does |
|------|------|--------------|
| `calculator` | built-in style | Safe arithmetic (AST evaluator, never `eval`). LangChain's old llm-math chain is deprecated, so this small tool replaces it. |
| `wikipedia` | LangChain built-in (`WikipediaQueryRun`) | General knowledge. |
| `duckduckgo_search` | LangChain built-in (`DuckDuckGoSearchRun`) | Web search, no API key. |
| `company_policy_lookup` | custom (mock data) | Remote work, leave, expenses, travel, hours, security, dress code. |
| `employee_database_query` | custom | **Read-only** SQL `SELECT` on an in-memory SQLite `employees` table (mock data). |
| `current_datetime` | custom | Date, weekday and time for a timezone. |
| `document_search` | custom | BM25 keyword search over `data/*.txt` (product FAQ, IT guide, onboarding). |

`CompanyToolkit` (a LangChain `BaseToolkit`) groups the four company tools. Every tool takes **one simple input**, so each works with both tool calling and the text-based ReAct agent.

**Documents:** the sample files are in `data/`. Put your own `.txt` files there (or set `DATA_DIR`). To search `product_reviews_dataset.csv` instead, set `DOC_SOURCE=csv` in `.env` (found in this folder or in `GenAI/`, or set `DATASET_PATH`).

---

## How It Works

**Tool calling (Tasks 5-6)**
```
User query -> LLM (tools bound with llm.bind_tools) -> tool_calls (name + args)
           -> your code runs the tool -> ToolMessage back to the LLM -> ... -> final answer
```
The LLM only *chooses* tools; `run_tool_calling` executes them and loops until the LLM answers in text.

**ReAct agent (Tasks 8-10)**
```
Question -> Thought -> Action -> Action Input -> Observation -> Thought -> ... -> Final Answer
```
`create_react_agent` + `AgentExecutor` (from the `langchain-classic` package) run the loop with the prompt in `app/agent.py`. The trace of every step is returned and printed.

**Robustness built in**
- Tool errors (bad SQL, unknown timezone, network failure) come back as *observations*, so the agent can read them and retry.
- Malformed ReAct output triggers an automatic retry (`handle_parsing_errors`).
- Iteration and time limits stop runaway loops with a friendly message.
- The database is read-only and accepts a single `SELECT`; the calculator rejects anything that is not arithmetic.
- LLM or network failures raise a clear `AgentError` instead of a stack trace.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM (must support tool calling) |
| `GROQ_REASONING_EFFORT` | `low` | Only for `openai/gpt-oss-*` |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0` / `1024` | Deterministic agent; keep tokens generous for reasoning models |
| `AGENT_MAX_ITERATIONS` / `AGENT_MAX_SECONDS` | `8` / `120` | ReAct limits |
| `TOOL_CALLING_MAX_STEPS` | `6` | Task 6 loop limit |
| `AGENT_MEMORY_TURNS` | `3` | Past Q/A pairs given to the agent |
| `WIKIPEDIA_TOP_K` / `SEARCH_MAX_RESULTS` | `2` / `3` | Tool result sizes |
| `DEFAULT_TIMEZONE` | `UTC` | Used when no timezone is given |
| `DOC_SOURCE` / `DATA_DIR` / `DATASET_PATH` | `files` / `data/` / auto | Documents for `document_search` |
| `LOG_LEVEL` | `INFO` | Logging |

---

## Troubleshooting

- **`GROQ_API_KEY is not set`:** create `.env` from `.env.example`.
- **Wikipedia / web search errors:** you are offline or rate-limited. The agent shows the error as an observation and tries something else; Task 9 test 1 needs internet.
- **Model/tool-calling errors mentioning the model:** your `GROQ_MODEL` may be retired or may not support tools; pick a current tool-calling model.
- **Agent stops early ("could not finish within the allowed steps"):** raise `AGENT_MAX_ITERATIONS`.
- **Wrong tool chosen or odd answers:** LLM behaviour varies slightly between runs; read the printed trace to see the reasoning. Lower-quality models need clearer questions.
- **Timezone errors on Windows:** `pip install -r requirements.txt` installs `tzdata`, which Windows needs.
- **`ddgs` / `wikipedia` import errors:** run `pip install -r requirements.txt` again.
