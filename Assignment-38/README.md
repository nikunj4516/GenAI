# GenAI Assignment 38 – CodeLlama Coding Assistant with Ollama

A local AI coding assistant: **CodeLlama (`codellama:7b`) served by Ollama**, used from Python (the `ollama` package and LangChain's `ChatOllama`)
and from a **Streamlit app**. It can **generate**, **explain**, **debug** and **optimize** Python code. Nothing leaves your computer and no API key is needed.

The sample code in the tasks works on `data/Movie_recommendation.csv` (for example "find the bug in code that sorts the movies by `vote_avg`").

## Folder structure

```
GenAI_Task(38)Nikunj/
├── data/Movie_recommendation.csv
├── PART1_CodeLlama_Ollama/                          Working with CodeLlama & Ollama
│   ├── task1_setup_codellama.py                     Task 1 – check Ollama, pull the model (--pull), verify it is loaded and answering
│   ├── task2_basic_interaction.py                   Task 2 – "check prime numbers" and "Explain this code": Ollama package AND LangChain
│   └── task3_code_assistant_features.py             Task 3 – generate_code / explain_code / fix_bug / optimize_code in action
├── PART2_CodeLlama_Application/                     Building the CodeLlama application
│   ├── task4_streamlit_code_assistant.py            Task 4 – the Streamlit app (text area, task dropdown, clear output)
│   ├── task5_prompt_engineering.py                  Task 5 – the prompt templates, and a measurement of their effect on the output format
│   └── task5_prompt_design_notes.md                 Task 5 – why the prompts are written this way
├── config.py  models.py  prompts.py  assistant.py  samples.py        (shared code)
├── run_all.py   requirements.txt   .env.example   .gitignore
```
`prompts.py` = the four prompt templates (Task 5) · `assistant.py` = the four functions of Task 3 and the checks · `models.py` = Ollama connection ·
`samples.py` = example inputs for every task type.

## Setup

1. **Install Ollama** from <https://ollama.com/download> (Linux: `curl -fsSL https://ollama.com/install.sh | sh`) and start it (the app, or `ollama serve`).
2. **Pull the model** (about 3.8 GB, needs roughly 8 GB of free RAM to run): `ollama pull codellama:7b`
3. **Python packages** (a virtual environment is recommended):
   ```bash
   python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
No `.env` file is needed. Copy `.env.example` to `.env` only to change a setting (model, temperature, context size, answer length, input limit).

## Running

```bash
python PART1_CodeLlama_Ollama/task1_setup_codellama.py            # check everything (add --pull to download the model)
python PART1_CodeLlama_Ollama/task2_basic_interaction.py
python PART1_CodeLlama_Ollama/task3_code_assistant_features.py
python PART2_CodeLlama_Application/task5_prompt_engineering.py
streamlit run PART2_CodeLlama_Application/task4_streamlit_code_assistant.py     # Task 4: the app
python run_all.py                                                 # Tasks 1, 2, 3 and 5 in order
```
A 7B model on a CPU needs a while per answer (often a minute or more); the first call also loads the model into memory.

## The app (Task 4)
* **Task type** dropdown: Generate Code · Explain Code · Debug Code · Optimize Code.
* **Text area** for the prompt (Generate) or the code; **Debug Code** adds an optional field for the error message / traceback.
* **Load example** fills in a ready-made input for the chosen task; **Run** sends it.
* The result is shown as formatted markdown (tab *Answer*); *Code only* shows the main code block with a copy button, a **.py download** and a syntax check;
  *Prompt sent* shows the exact messages that went to the model. Warnings appear when an answer misses a section, has no code block, is cut off or does not parse.
* The sidebar shows whether Ollama and the model are ready, and a temperature slider.

## Prompt engineering (Task 5) in short
Each task type has a `ChatPromptTemplate` (system + human message). The system message gives the role, 4 short rules and a **fixed list of markdown headings**
(for example *Problem / Fixed code / What was changed*); all code must be in ```` ```python ```` blocks. `assistant.run_task` checks the answer against that format and
asks the model **once more** if it was ignored (a cut-off answer is only flagged). Details: `task5_prompt_design_notes.md`.

## Safety and limits
* Generated code is **never executed** – only parsed with `ast.parse` to catch syntax errors. Run and review it yourself.
* Input is limited (`MAX_INPUT_CHARS`, default 6000 characters): the model's context window is small (`OLLAMA_NUM_CTX`, default 4096 tokens) and the answer must fit in it too.
* A 7B model makes mistakes. The format checks say nothing about whether a fix or an optimization is *correct*.

## Testing notes (honest)
The sandbox this was built in has **no Ollama and no CodeLlama**, so the real model was never run. What was verified: every task file and the Streamlit app
(Streamlit's `AppTest` for all four task types, empty input, example loading, the retry and the warnings, plus a headless start of the real server) against a **small
stand-in for the Ollama HTTP API** that returns fixed, well-formed answers. That checks the wiring – the Ollama package and LangChain calls, streaming, the prompts as
messages (system + human, plus the reminder on a retry), format checking, syntax checking, the pull progress and all error messages (Ollama not running, model not pulled,
empty or too long input). **Not verified:** how well CodeLlama 7B follows the format and how good its code is, response times, the real `ollama pull`. Expect some answers
to need the retry or to still be flagged – that is what the checks are for. The sample bugs and the slow sample were run to confirm they behave as described
(`KeyError: 'vote_avg'`, `ZeroDivisionError`, the nested-loop sample finds 3 duplicate titles in about 3 seconds).

## Troubleshooting
* **`Cannot reach the Ollama server`** → start Ollama (the app, or `ollama serve`). A different address: set `OLLAMA_BASE_URL` in `.env`.
* **`The model 'codellama:7b' has not been pulled`** → `ollama pull codellama:7b` (or run Task 1 with `--pull`).
* **Very slow or out-of-memory** → close other programs; use a smaller `OLLAMA_MAX_TOKENS`; a GPU makes it much faster.
* **Answer is cut off** → raise `OLLAMA_MAX_TOKENS` (and `OLLAMA_NUM_CTX` if you send long code).
* **The answer ignores the format** → lower the temperature in the sidebar; send shorter code; press Run again.
* **Another model** (for example `codellama:13b`) → set `OLLAMA_MODEL` in `.env` and pull it first.
