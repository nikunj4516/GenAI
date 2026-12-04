# GenAI Assignment 34 – Text Summarization using LangChain

Four summarization pipelines built with **LangChain** and compared on one long document:
**prompt-based**, **stuff chain**, **map-reduce chain** and **refine chain** (the chains use `load_summarize_chain()`).
No fine-tuning. Works with **OpenAI**, **Ollama** (free, local) or **Groq**, chosen in `.env`.

## The document
`data/science_fiction_report.txt` – a report of about **16,000 characters (4–5 pages, 6 chunks of 3,000 characters)** on the 30
most popular Science Fiction movies, **written by `prepare_data.py` from `data/Movie_recommendation.csv`** (introduction with
statistics computed from the CSV, one paragraph per movie, an analysis and a conclusion). Nothing is invented. To summarize your
own text use `task13_document_summarizer.py --file your.txt --method refine`.

## Folder structure

```
GenAI_Task(34)Nikunj/
├── data/
│   ├── Movie_recommendation.csv              source data
│   ├── science_fiction_report.txt            the document that is summarized (made by prepare_data.py)
│   └── key_facts.json                        8 key titles, used by a rough coverage measure in the comparison
├── PART1_Basic_Summarization/
│   ├── task1_load_prepare_text.py            Task 1  – load (TextLoader), characters, preview
│   ├── task2_prompt_based_summary.py         Task 2  – PromptTemplate (system instruction + {text}) -> LLM
│   └── task3_prompt_variations.py            Task 3  – short (5-6 lines) vs bullet-point summary
├── PART2_Stuff_Chain/
│   ├── task4_why_stuff_chain.md              Task 4  – conceptual answers
│   ├── task5_stuff_summarization_chain.py    Task 5  – load_summarize_chain(chain_type="stuff")
│   └── task6_compare_prompt_vs_stuff.py      Task 6  – prompt vs stuff, quality and limitations
├── PART3_Map_Reduce_Chain/
│   ├── task7_why_map_reduce.md               Task 7  – conceptual answers
│   ├── task8_map_reduce_chain.py             Task 8  – split + load_summarize_chain(chain_type="map_reduce")
│   └── task9_analyze_map_outputs.py          Task 9  – chunk summaries and what the reduce step keeps
├── PART4_Refine_Chain/
│   ├── task10_understanding_refine.md        Task 10 – conceptual answers
│   ├── task11_refine_chain.py                Task 11 – load_summarize_chain(chain_type="refine"), step by step
│   └── task12_compare_all_methods.py         Task 12 – all four methods compared
├── PART5_Mini_Project/
│   ├── task13_document_summarizer.py         Task 13 – summarize_document(text, method) + command-line app
│   └── task14_observations_insights.md       Task 14 – written answers
├── config.py  models.py  docs.py  summarizers.py  metrics.py  prepare_data.py     (shared code)
├── run_all.py        runs the code tasks in order
├── requirements.txt  .env.example  .gitignore
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # OpenAI: put your key after OPENAI_API_KEY=
```
Free local option: install Ollama, `ollama pull llama3`, set `LLM_PROVIDER=ollama`. `OLLAMA_NUM_CTX` (default 8192) raises Ollama's
small default window; without it a long text would be **silently cut** and the summary would miss the end of the document.
Groq: `LLM_PROVIDER=groq` and `GROQ_API_KEY`. Keys stay in `.env` (ignored by Git) and are never printed. Default OpenAI model:
`gpt-6-luna` (change with `OPENAI_CHAT_MODEL`).

## Running

```bash
python run_all.py                                                        # everything
python PART1_Basic_Summarization/task1_load_prepare_text.py              # or any single task (Task 1 needs no LLM)
python PART5_Mini_Project/task13_document_summarizer.py                  # demo of summarize_document for all methods
python PART5_Mini_Project/task13_document_summarizer.py --file notes.txt --method refine
```

## Task 13 – the reusable function

```python
from summarizers import summarize_document

summary = summarize_document(text, method="map_reduce")     # "prompt" | "stuff" | "map_reduce" | "refine"
```
It validates the input (empty text or an unknown method raise a clear `ValueError` before any LLM call). `summarizers.run_method(text, method)`
returns the summary plus the intermediate steps, number of LLM calls and time.

## How the four methods differ (what the tasks measure)

| Method | LLM calls | Prompt size | Idea |
|---|---|---|---|
| prompt | 1 | whole text | hand-written PromptTemplate -> LLM |
| stuff | 1 | whole text | same, through `load_summarize_chain("stuff")` |
| map_reduce | chunks + 1 | one chunk | summarize every chunk, then combine the summaries |
| refine | chunks (sequential) | summary + one chunk | improve one summary chunk by chunk |

All methods use the same system instruction and the same target length (about 150 words), so the comparison is fair.
Task 12 prints time, calls, largest prompt, a key-title coverage count and an LLM score for quality and coherence; the LLM scores
are opinions that vary from run to run, so **read the summaries yourself**.

## Design notes
- `load_summarize_chain` lives in `langchain_classic` in LangChain 1.x (it is the "classic" chain API the assignment asks for);
  `requirements.txt` includes `langchain-classic`.
- These chains count tokens to decide whether chunk summaries still fit into one prompt. LangChain's default counters download a
  tokenizer from the internet, which would fail for an offline Ollama setup, so `models.py` counts tokens locally (characters / 4).

## Testing notes (honest)
Run end to end in a sandbox **without a real LLM key, internet or Ollama**, against a small local stand-in for the chat API (it
"summarizes" by listing the movie titles it finds in the prompt). That verified the wiring: loading and splitting, all four
chains through `load_summarize_chain` (calls: stuff 1, map-reduce 6+1, refine 6), intermediate steps, `summarize_document`,
the command-line app, the OpenAI and Groq clients, and the error messages (no key, wrong key, Ollama not running, missing document).
It did **not** verify real summary quality: the summaries, coverage counts and LLM scores you get from a real model will differ,
and a PASS here means "the code ran correctly", not "the summary is good". The Ollama path was not run.

## Troubleshooting
- **OPENAI_API_KEY is not set** → create `.env` from `.env.example`, or use `LLM_PROVIDER=ollama`.
- **data/science_fiction_report.txt not found** → `python prepare_data.py`.
- **Ollama summary ignores the end of the text** → raise `OLLAMA_NUM_CTX` (a bigger context needs more RAM).
- **Model not found / temperature error** → set `OPENAI_CHAT_MODEL`; leave `OPENAI_TEMPERATURE` empty.
- **A "key titles" or score check looks low** → read the summary: the model may have used different wording or fewer examples.
