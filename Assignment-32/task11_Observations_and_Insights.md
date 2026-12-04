# Task 11: Observations & Insights

## 1. Benefits of Tool-Augmented Agents

- **Accurate results:** A calculator and a clock tool give exact numbers and dates, where an LLM alone would guess.
- **Fresh and private knowledge:** Wikipedia and web search bring current facts. Database and document tools bring company data the model never saw.
- **Fewer hallucinations:** Answers are based on tool results, which can be inspected.
- **Multi-step problems:** The agent can chain tools, for example a database query followed by a calculation (Task 9, test 3).
- **Self-correction:** If a tool returns an error, such as a wrong SQL column, the agent reads it and tries again.
- **Transparency:** The Thought / Action / Observation trace shows why each answer was given.
- **Easy to extend:** A new capability is just a new tool with a clear name and description.

## 2. Challenges with Agents

- **Latency and cost:** Every reasoning step is another LLM call, so an agent is slower and costlier than one direct answer.
- **Wrong tool or wrong input:** The model may pick the wrong tool or send a badly formed input. Clear tool descriptions and simple single-input tools reduce this.
- **Format errors:** A ReAct agent must follow a strict text format. Parsing errors need a retry mechanism (`handle_parsing_errors`).
- **Loops:** An agent can repeat itself without progress, so an iteration limit and a time limit are required.
- **Safety:** Tools can have side effects. This project keeps the database read-only, rejects anything but a single `SELECT`, and uses an AST-based calculator instead of `eval`.
- **Unreliable external tools:** Wikipedia and web search can fail or be rate-limited, so tool errors are returned as observations instead of crashing.
- **Non-determinism and testing:** The same question can follow different reasoning paths, so tests should check the key facts and the tools used, not exact wording.
- **Prompt injection:** Text returned by tools (web pages, documents) could contain instructions, so tool output must be treated as data.

## 3. Difference Between Chains and Agents

| Chain | Agent |
|-------|-------|
| The steps are fixed by the developer in code | The LLM decides the steps at run time |
| Same path for every input | Different tools and a different number of steps per input |
| Predictable, fast, cheap | Flexible, but slower and less predictable |
| Easy to test | Harder to test and to bound |
| Example: retrieve, then prompt, then answer | Example: think, call a tool, observe, think again, call another tool, answer |

In this project `run_tool_calling` and the ReAct `AgentExecutor` are loops, and the model decides when the loop ends.

## 4. When to Use Agents Over RAG

| Use plain RAG when | Use an agent when |
|--------------------|-------------------|
| The task is "answer from these documents" | The task needs several kinds of actions or sources |
| One retrieval step is enough | The question needs several steps (query data, then calculate, then explain) |
| You want low latency, low cost and predictable behaviour | You need calculations, live data, databases or real actions |
| All knowledge sits in one document collection | Knowledge is spread over documents, APIs and databases |

**Best of both:** RAG can be one tool of an agent. In this project `document_search` is exactly that: the agent decides whether a question needs the documents, the database, a policy lookup, the web or just a calculator.

## Observations From This Project

- Simple tools with one input and a precise description were chosen correctly far more reliably than vague ones.
- Returning errors as text (not exceptions) let the agent recover from bad inputs.
- Showing the full trace made debugging easy: wrong answers could be traced to a wrong tool input or a missing tool.
- Tool binding (Tasks 5 and 6) is more compact, and the ReAct agent (Tasks 8 to 10) shows its reasoning in plain text.

## Limitations

- The employee database and the policies are mock data.
- Web search uses DuckDuckGo without an API key, which can be rate-limited.
- Document search is keyword-based (BM25). It is simple and fast, but it does not understand synonyms the way embeddings do.
- Agent memory keeps only the last few turns and is lost when the program ends.
