# Assignment 30: ChatGroq RAG Application with Streamlit UI

A fast, real-time **document Q&A chatbot**. Upload PDF or text files, ask questions, and get answers that stream in from **Groq** (`ChatGroq`), grounded only in your documents, with sources, timings and conversation memory.

**Stack:** ChatGroq (langchain-groq) · LangChain (loaders, splitter, prompts, LCEL) · HuggingFace `all-MiniLM-L6-v2` embeddings · FAISS · Streamlit.

---

## Project Structure

```
GenAI/
├── product_reviews_dataset.csv                  <- optional (only used with DOC_SOURCE=csv)
└── GenAI_Task(30)Nikunj/
    ├── PART 1 — Groq Setup & Basic Chat/
    │   ├── task1_chatgroq_setup.py
    │   └── task2_basic_chat.py
    ├── PART 2 — RAG Backend Pipeline/
    │   ├── task3_load_and_split_documents.py
    │   ├── task4_embeddings_vector_store.py
    │   └── task5_rag_prompt_template.py
    ├── PART 3 — ChatGroq RAG Chain/
    │   └── task6_build_rag_chain.py
    ├── PART 4 — Streamlit UI/
    │   ├── task7_streamlit_chat_interface.py    (UI skeleton, placeholder reply)
    │   └── task8_integrate_rag_with_ui.py       (UI + RAG backend)
    ├── PART 5 — Testing & Validation/
    │   └── task9_multi_turn_chat_testing.py
    ├── PART 6 — Mini Project Deliverable/
    │   ├── task10_final_chatgroq_rag_app.py     (the final app)
    │   └── task11_Observations_and_Insights.md
    ├── app/                                     <- shared code used by every task
    │   ├── config.py            (env vars, settings)
    │   ├── logger.py            (console + logs/app.log)
    │   ├── llm.py               (ChatGroq factory)
    │   ├── document_loader.py   (TextLoader / PyPDFLoader; sample folder + uploaded files)
    │   ├── vector_store.py      (splitter, embeddings, FAISS, retriever, KnowledgeBase)
    │   ├── prompts.py           (ChatPromptTemplate: context + history + question)
    │   ├── history.py           (message storage + trimming)
    │   ├── rag_chain.py         (LCEL chain, streaming, timings, ConversationalRAG)
    │   └── streamlit_helpers.py (cached models, dynamic loading of uploads)
    ├── data/                    <- 4 sample .txt documents (Groq, RAG, Streamlit, grounding)
    ├── .streamlit/config.toml   <- upload limit (50 MB) and theme
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    └── README.md
```

`logs/` and `vectorstore/` are created automatically when needed.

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

The first run downloads the embedding model (about 90 MB).

> **Model note:** `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were retired by Groq on **16 Aug 2026**. This project defaults to **`openai/gpt-oss-120b`**. Change it with `GROQ_MODEL` in `.env`; for even lower latency you can try a smaller model from the current list at https://console.groq.com/docs/models.

---

## Run the Final App (Task 10)

Run from the project folder (the folder that contains `.streamlit/`):

```bash
streamlit run "PART 6 — Mini Project Deliverable/task10_final_chatgroq_rag_app.py"
```

1. Upload one or more **PDF / text files** in the sidebar (or switch on **Use the sample documents**).
2. Ask a question. The answer streams in; under it you see the **sources** and **timings** (search, first token, total).
3. Ask follow-ups ("Explain more", "Why is that?"): the bot remembers the conversation.
4. Uploading different files starts a fresh conversation. **Clear conversation** resets it manually.

**Features:** dynamic document loading · streaming answers · timings under every reply · sources with file and page · adjustable number of retrieved chunks · conversation memory with trimming · friendly handling of bad files, empty questions, missing API key, rate limits and network errors.

---

## Run the Tasks

| Task | Needs API key? | Command |
|------|:---:|---------|
| 1 | yes | `python "PART 1 — Groq Setup & Basic Chat/task1_chatgroq_setup.py"` |
| 2 | yes | `python "PART 1 — Groq Setup & Basic Chat/task2_basic_chat.py"` |
| 3 | no | `python "PART 2 — RAG Backend Pipeline/task3_load_and_split_documents.py"` |
| 4 | no | `python "PART 2 — RAG Backend Pipeline/task4_embeddings_vector_store.py"` |
| 5 | no | `python "PART 2 — RAG Backend Pipeline/task5_rag_prompt_template.py"` |
| 6 | yes | `python "PART 3 — ChatGroq RAG Chain/task6_build_rag_chain.py"` |
| 7 | no | `streamlit run "PART 4 — Streamlit UI/task7_streamlit_chat_interface.py"` |
| 8 | yes | `streamlit run "PART 4 — Streamlit UI/task8_integrate_rag_with_ui.py"` |
| 9 | yes | `python "PART 5 — Testing & Validation/task9_multi_turn_chat_testing.py"` |
| 10 | yes | `streamlit run "PART 6 — Mini Project Deliverable/task10_final_chatgroq_rag_app.py"` |
| 11 | - | read `PART 6 — Mini Project Deliverable/task11_Observations_and_Insights.md` |

Tasks 3 to 6 and 9 use the sample documents in `data/`. To use your own files there, put `.txt` / `.pdf` files in `data/` (or set `DATA_DIR`). The Task 9 test questions are written for the sample documents, so edit them at the top of the script if you change the files. To use `product_reviews_dataset.csv` in the command-line tasks, set `DOC_SOURCE=csv` in `.env` (found in this folder or in `GenAI/`, or set `DATASET_PATH`).

---

## How It Works

```
Upload PDF/TXT --> loaders --> RecursiveCharacterTextSplitter --> embeddings --> FAISS (in memory, cached)

Question
   |  (follow-up?) rewrite into a standalone question using the chat history
   v
Retriever (top-k) --> Context
                         |
    System rules + Context + MessagesPlaceholder(history) + Question
                         v
                 ChatGroq (streamed) --> Answer + sources + timings --> stored in chat history
```

- **Grounding:** the prompt allows answers only from the retrieved context and requires "I don't know" otherwise. History is used only to understand the question, never as a source of facts. Temperature is low (0.1).
- **Speed:** Groq inference, streaming output, cached embedding model / LLM client / FAISS index (`st.cache_resource`), and a visible timing line.
- **Memory:** after each answer the human and AI messages are stored in `st.session_state`; the oldest are trimmed (default: last 6 messages).
- **Errors:** failures never show a stack trace. A bad file is skipped with a warning and the good files still work; a failed answer shows a message and keeps the conversation.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM |
| `GROQ_REASONING_EFFORT` | `low` | Only for `openai/gpt-oss-*` (`low` / `medium` / `high`) |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.1` / `1024` | Keep tokens generous for reasoning models |
| `LATENCY_THRESHOLD_SECONDS` | `5` | Speed check in Tasks 2 and 9 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `100` | Chunking |
| `TOP_K` | `4` | Chunks retrieved (the UI has a slider) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embeddings |
| `HISTORY_TRIM_MODE` | `messages` | `messages` or `tokens` |
| `MAX_HISTORY_MESSAGES` / `MAX_HISTORY_TOKENS` | `6` / `800` | Memory limits |
| `CONDENSE_QUESTIONS` | `true` | Rewrite follow-ups before retrieval (one extra, fast LLM call per follow-up) |
| `MAX_UPLOAD_MB` | `50` | Per-file limit (also set in `.streamlit/config.toml`) |
| `DOC_SOURCE` / `DATA_DIR` / `DATASET_PATH` | `files` / `data/` / auto | Documents for the command-line tasks |
| `LOG_LEVEL` | `INFO` | Logging |

---

## Troubleshooting

- **`GROQ_API_KEY is not set`:** create `.env` from `.env.example` and restart Streamlit.
- **HTTP/model error mentioning the model:** your `GROQ_MODEL` may have been retired; pick a current one from the Groq models page.
- **Rate-limit message:** wait a few seconds and ask again (free accounts have limits).
- **`Could not load embedding model`:** run `pip install -r requirements.txt` and check your internet for the first download.
- **"No text found" for a PDF:** it is probably a scanned image; use a text-based PDF or run OCR first.
- **Slow first question:** the embedding model and index are built once, then cached.
- **Empty-answer error:** increase `LLM_MAX_TOKENS` (reasoning models use part of the budget for thinking).
- **Follow-ups answered with "I don't know":** the topic may have been trimmed from history; raise `MAX_HISTORY_MESSAGES`.
