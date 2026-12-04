# Assignment 35: Text-to-Math Agent

An AI assistant that solves **math word problems step by step**. A LangChain ReAct agent understands the problem, breaks it into steps, does **every calculation with a tool**, and returns a clear final answer. A Streamlit app keeps the conversation in `st.session_state`, so follow-ups like *"now add 18% GST to that"* keep their maths context.

**Stack:** LangChain (`create_react_agent`, `AgentExecutor`, `@tool`) · Groq `ChatGroq` as the LLM · SymPy (equation solver) · Streamlit.

---

## Project Structure

```
GenAI/
└── GenAI_Task(35)Nikunj/
    ├── PART 1 — Text-to-Math Agent Overview/
    │   └── task1_text_to_math_overview.md            (conceptual answers)
    ├── PART 2 — Build Text-to-Math Agent/
    │   ├── task2a_build_math_agent.py                (build the agent + a worked example)
    │   └── task2b_test_math_agent.py                 (arithmetic, percentage, algebra tests)
    ├── PART 3 — Session State Streamlit App/
    │   └── task3_streamlit_math_app.py               (the Streamlit app)
    ├── app/                                          <- shared code
    │   ├── config.py        (env vars, settings)
    │   ├── logger.py        (console + logs/app.log)
    │   ├── llm.py           (ChatGroq factory)
    │   ├── math_tools.py    (safe calculator + equation solver)
    │   └── math_agent.py    (ReAct prompt, MathSolver with memory, trace)
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    └── README.md
```

`logs/` is created automatically. This assignment needs no dataset, so no CSV is used.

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

> **Model note:** `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were retired by Groq on **16 Aug 2026**. This project defaults to **`openai/gpt-oss-120b`**. Change it with `GROQ_MODEL` in `.env` (current list: https://console.groq.com/docs/models).

---

## Run

| Task | Command |
|------|---------|
| 1 | read `PART 1 — Text-to-Math Agent Overview/task1_text_to_math_overview.md` |
| 2 (build) | `python "PART 2 — Build Text-to-Math Agent/task2a_build_math_agent.py"` |
| 2 (test) | `python "PART 2 — Build Text-to-Math Agent/task2b_test_math_agent.py"` (add `--quiet` to hide traces) |
| 3 (app) | `streamlit run "PART 3 — Session State Streamlit App/task3_streamlit_math_app.py"` |

Example problems:
- *Arithmetic:* "Riya buys 3 notebooks at 45 rupees each and 2 pens at 12 rupees each. She pays with a 500 rupee note. How much change does she get?"
- *Percentage:* "A jacket costs 2,400 rupees. It gets a 15% discount, then 18% GST is added. What is the final price?"
- *Algebra:* "Solve for x: 3x + 7 = 25" or "The sum of two consecutive integers is 85. Find them."
- *Follow-ups (in the app):* "Now add 18% GST to that." · "Double that result."

---

## How It Works

```
Word problem -> Thought -> Action (calculator / solve_equation) -> Observation -> ... -> Final Answer
                  ^                                                  |
                  +--------------------- repeat ---------------------+
```

**Tools** (`app/math_tools.py`)
| Tool | Use | Notes |
|------|-----|-------|
| `calculator` | all arithmetic and percentages | Safe AST evaluator, never `eval`. Understands `2,450`, `15% of 80`, `^`, `sqrt`, `round` and `ans` (the previous result). |
| `solve_equation` | algebra with one unknown | SymPy. `3*x + 7 = 25` gives `x = 6`; quadratics give both roots; reports "no real solution" or "always true" correctly. |

Both tools return readable errors instead of raising, so the agent can read a mistake and correct itself.

**Required answer format** (set in the prompt, `app/math_agent.py`):
```
Steps:
1. ...
2. ...
Answer: <final value with unit>
```
`MathSolver` reads the `Answer:` line, stores its first number as the previous result, and shows the steps and the full Thought / Action / Observation trace.

**Session state and math context** (`PART 3` app)
- `st.session_state.messages`: the chat transcript on screen.
- `st.session_state.history`: every previous question and answer (listed in the sidebar).
- `st.session_state.solver`: the agent with its memory of the last problems and the previous result.
- A follow-up receives the earlier problems in its prompt **and** can use `ans` in the calculator, so "add 18% GST to that" computes exactly from the previous number.
- Unsolved attempts (step limit reached) are shown but not stored, so they cannot corrupt the context. **Clear session** resets everything.

**Robustness:** step and time limits stop runaway loops; malformed model output triggers an automatic retry; model/network failures show a friendly message and keep the earlier history; blank or oversized input is rejected; a missing API key shows a clear message.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM |
| `GROQ_REASONING_EFFORT` | `low` | Only for `openai/gpt-oss-*` |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0` / `1536` | Deterministic; keep tokens generous for reasoning models |
| `AGENT_MAX_ITERATIONS` / `AGENT_MAX_SECONDS` | `10` / `120` | Reasoning limits per problem |
| `MEMORY_TURNS` | `5` | Previous problems given to the agent as context |
| `LOG_LEVEL` | `INFO` | Logging |

---

## Troubleshooting

- **`GROQ_API_KEY is not set`:** create `.env` from `.env.example` and restart Streamlit.
- **Wrong or odd answers:** LLM behaviour varies slightly; open "Show the agent's reasoning" to see which step went wrong. A calculator or solver result in the trace is always exact.
- **"Could not finish within the allowed steps":** raise `AGENT_MAX_ITERATIONS`, or split the problem into smaller parts.
- **Empty or truncated answers:** increase `LLM_MAX_TOKENS` (reasoning models spend part of it on thinking).
- **A follow-up ignores earlier context:** the problem may be older than `MEMORY_TURNS`; raise it. `ans` always holds the most recent numeric result.
- **Several unknowns (x and y):** `solve_equation` handles one unknown per call; the agent can solve step by step or substitute.
