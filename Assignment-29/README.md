# GenAI Assignment 29 – Q&A Chatbot Application (OpenAI & Ollama)

A general-purpose Q&A chatbot built with **LangChain**, in two versions – **OpenAI** (cloud) and **Ollama / llama3**
(open-source, local) – plus one app that switches between them. Pure Q&A: **no RAG, no fine-tuning**, simple UI.

## Folder structure

```
GenAI_Task(29)Nikunj/
├── data/Movie_recommendation.csv                      (course dataset - not used, this assignment has no RAG)
├── PART1_OpenAI_QA_Chatbot/
│   ├── task1_openai_setup.py                Task 1 – API key from env + ChatOpenAI
│   ├── task2_basic_openai_qa.py             Task 2 – ChatPromptTemplate + 5 questions
│   └── task3_multi_turn_openai.py           Task 3 – conversation history, follow-ups (optional task)
├── PART2_Ollama_QA_Chatbot/
│   ├── task4_ollama_setup.py                Task 4 – verify Ollama + llama3 are running
│   ├── task5_ollama_chat_model.py           Task 5 – ChatOllama with the SAME prompt template
│   ├── task6_compare_openai_vs_ollama.py    Task 6 – side-by-side answers + measured latency
│   └── task6_comparison.md                  Task 6 – quality / latency / cost / privacy
├── PART3_Unified_QA_App/
│   ├── task7_model_switch.py                Task 7 – demo of get_answer(question, model_type)
│   ├── task8_chatbot_cli.py                 Task 8 – CLI app (choose model, chat)
│   └── task8_streamlit_app.py               Task 8 – Streamlit app (sidebar model choice)
├── PART4_Observations_Insights/
│   └── task9_conceptual_answers.md          Task 9 – four short answers
├── config.py  models.py  qa.py  history.py                  (shared code)
├── run_all.py        runs Tasks 1–7 in order
├── requirements.txt  .env.example  .gitignore
```

`qa.py` holds the real logic: `BASIC_PROMPT` (system + human), `CHAT_PROMPT` (adds `MessagesPlaceholder` for history),
`get_answer(question, model_type="openai")` (Task 7) and a small `Conversation` class (memory + model switch).
`models.py` creates `ChatOpenAI` / `ChatOllama` and turns errors into clear messages.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # put your key after OPENAI_API_KEY=   (only needed for the OpenAI parts)

# for the Ollama parts (Task 4):
#   install Ollama from https://ollama.com/download, start it, then
ollama pull llama3
ollama list                   # llama3 must be listed
```

The key lives only in `.env` (ignored by Git) and is never printed. Default OpenAI model: `gpt-6-luna`
(change with `OPENAI_CHAT_MODEL=` in `.env`). Both models are available side by side – you do **not** need to set a
provider; the model is chosen per question.

## Running

```bash
python run_all.py                                              # Tasks 1-7 in order
python PART1_OpenAI_QA_Chatbot/task2_basic_openai_qa.py        # or any single task

python PART3_Unified_QA_App/task8_chatbot_cli.py               # CLI: asks which model, then chat
python PART3_Unified_QA_App/task8_chatbot_cli.py --model ollama
python PART3_Unified_QA_App/task8_chatbot_cli.py --question "What is DNS?" --model openai
streamlit run PART3_Unified_QA_App/task8_streamlit_app.py      # Streamlit UI
```

CLI commands: `/openai` `/ollama` (switch) `/model` `/reset` `/history` `/help` `/exit`.

## Tasks

| Task | What it does |
|---|---|
| 1 | Reads `OPENAI_API_KEY` from the environment / `.env`, creates `ChatOpenAI`, sends a test message. |
| 2 | `ChatPromptTemplate` (system + human) → OpenAI → printed answers for 5 different questions. |
| 3 | Same questions with follow-ups, first **without** and then **with** history, to show how context is handled. |
| 4 | Shows the install/pull commands, checks the Ollama server and the `llama3` model, sends a test message. |
| 5 | `ChatOllama` with the **same** `BASIC_PROMPT` and the same 5 questions. |
| 6 | Runs the 5 questions on both models, prints answers side by side and measures latency; written comparison in `task6_comparison.md`. |
| 7 | `get_answer(question, model_type="openai")` – validates input, switches between OpenAI and Ollama. |
| 8 | CLI and Streamlit apps: ask questions, choose the model, see the answer with model name and response time. Memory is shared, so you can switch model mid-chat. |
| 9 | Written answers: when to prefer OpenAI / open-source, production trade-offs, cost and scalability. |

## Design notes

- One prompt, two models: only the model object changes, so the comparison is fair.
- The model itself has no memory; the chatbot stores the messages and sends the last 12 (`MAX_HISTORY_MESSAGES`) with each
  question, never starting on an orphaned AI reply.
- If a model is not available (no key, Ollama not running, model not pulled) the task or app says what to do instead of
  crashing, and `run_all.py` continues with the next task.
- `data/Movie_recommendation.csv` is included for consistency with earlier assignments; this assignment has no RAG, so it is not read.

## Testing notes (honest)

The code was run end to end in a sandbox that has **no real OpenAI key, no internet and no Ollama**, using small local
stand-in servers that imitate the OpenAI and Ollama chat APIs (including the Streamlit app via `streamlit.testing`).
That verified the wiring: key handling, `ChatOpenAI` / `ChatOllama` calls, prompt templates, history and model switching,
the CLI commands, the Streamlit app, and the error messages for a missing key, a wrong key, Ollama not running and a
model that is not pulled. It did **not** verify real answer quality or real latency; the answers and timings in Tasks 3 and 6 will come
from your real models when you run it, and you should judge them yourself.

## Troubleshooting

- **OPENAI_API_KEY is not set** → create `.env` from `.env.example`.
- **Model not found / temperature error** → set `OPENAI_CHAT_MODEL` to a model your account can use; leave `OPENAI_TEMPERATURE` empty.
- **Cannot reach the Ollama server** → start the Ollama app or run `ollama serve`.
- **Ollama model has not been pulled** → `ollama pull llama3`.
- **Ollama is slow** → the first answer loads the model; without a GPU use a smaller model (`OLLAMA_MODEL=llama3.2`).
