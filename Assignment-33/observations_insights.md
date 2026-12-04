# Observations & Insights (short answers)

## 1. Why SQL agents are better than manual SQL generation
- **Manual generation** (one prompt: "write SQL for this question") is a single blind shot: the model guesses table and column
  names, and a wrong query simply fails. A person has to run it, read the result and explain it.
- A **SQL agent** works in a loop: it *lists the tables, reads the schema, writes the query, runs it, reads the result or the
  error, fixes the query if needed, and then answers in plain language*. It therefore uses the real table and column names,
  recovers from mistakes, can run several queries (or query several databases) for one question, and returns an answer, not
  just code.
- Business users get answers without knowing SQL, and the answer is based on the real query result.
- A caveat: an agent makes several LLM calls, so it is slower and costs more than a single prompt, and it is still a model:
  results must be checked on important decisions (Task 7 compares the answers with independently computed figures).

## 2. Difference between SQL Agent and RAG
| | SQL Agent | RAG |
|---|---|---|
| Data | structured tables (SQLite, MySQL) | unstructured text (PDFs, web pages, notes) |
| How the right information is found | the LLM writes SQL, the database computes the exact result | text is split into chunks, embedded, and the most *similar* chunks are retrieved |
| Good at | counts, sums, averages, rankings, filters, joins | explaining, summarising, answering from documents |
| Exactness | exact (the database calculates) | approximate (depends on retrieval quality) |
| Typical failure | wrong or ambiguous SQL, wrong table | the relevant chunk is not retrieved |
In short: RAG *retrieves text and lets the LLM read it*; a SQL agent *lets the database calculate and the LLM report it*.

## 3. Risks of allowing unrestricted SQL access
- **Data loss or tampering:** a model (or a prompt-injected question) can produce `DELETE`, `UPDATE` or `DROP`.
- **Data leakage:** an unrestricted agent can read salaries, personal data or other tables the user should never see.
- **Prompt injection:** text stored in the database or typed by the user can instruct the model to run harmful queries.
- **Performance and cost:** an expensive query (full scans, big joins, no `LIMIT`) can slow down or lock a production database.
- **Wrong answers presented confidently:** a wrong join or filter gives plausible but incorrect numbers.
- **Mitigations used in this project:** read-only connections (SQLite `mode=ro`, MySQL `READ ONLY` session), a prompt that forbids
  writes and asks for clarification, a row limit (`top_k`) and a step limit. In production also use a database user with
  `SELECT` rights on only the needed tables, query timeouts, and logging of every generated query.
