# Assignment 28: Q&A RAG Chatbot with Message History (LangChain)

A conversational **Document Q&A assistant**: it answers only from your documents, remembers the conversation, understands follow-ups such as *"Explain more"*, and trims old history so prompts stay small.

**Stack:** LangChain (loaders, splitters, prompts, LCEL) · HuggingFace `all-MiniLM-L6-v2` embeddings · FAISS · Groq LLM (`openai/gpt-oss-120b`) · optional Streamlit UI.

---

## Project Structure

```
GenAI/
├── product_reviews_dataset.csv                  <- optional (only used with DOC_SOURCE=csv)
└── GenAI_Task(28)Nikunj/
    ├── PART 1 — Document Ingestion for RAG/
    │   ├── task1_load_documents.py
    │   └── task2_split_documents.py
    ├── PART 2 — Vector Store & Retriever/
    │   ├── task3_create_embeddings.py
    │   └── task4_vector_store_retriever.py
    ├── PART 3 — Prompt with Message History/
    │   └── task5_rag_prompt_template.py
    ├── PART 4 — Q&A RAG Chain with Message History/
    │   ├── task6_build_rag_chain.py
    │   ├── task7_maintain_message_history.py
    │   └── task8_trim_chat_history.py
    ├── PART 5 — Testing the Conversational RAG Bot/
    │   └── task9_multi_turn_testing.py
    ├── PART 6 — Mini Project Conversational RAG Assistant/
    │   ├── task10_final_chatbot.py              (command-line chat)
    │   ├── task10_streamlit_app.py              (optional chat UI)
    │   └── task11_Observations_and_Insights.md
    ├── app/                                     <- shared code used by every task
    │   ├── config.py            (env vars, settings)
    │   ├── logger.py            (console + logs/app.log)
    │   ├── document_loader.py   (TextLoader / PyPDFLoader / CSVLoader)
    │   ├── vector_store.py      (splitter, embeddings, FAISS, retriever)
    │   ├── prompts.py           (ChatPromptTemplate + MessagesPlaceholder)
    │   ├── llm.py               (ChatGroq factory)
    │   ├── history.py           (message storage + trimming)
    │   └── rag_chain.py         (LCEL chain + ConversationalRAG)
    ├── data/                    <- knowledge base: 4 sample .txt files (replace with your own)
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    └── README.md
```

`logs/` and `vectorstore/` are created automatically.

> The assignment numbers its tasks 1, 3, 4, 5 ... (there is no Task 2). Chunking is required before embeddings, so it is included as `task2_split_documents.py`.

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

The first run downloads the embedding model (about 90 MB) and builds the FAISS index. Later runs load it from `vectorstore/`, and it rebuilds automatically if your documents or chunk settings change.

> **Model note:** `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were retired by Groq on **16 Aug 2026**. This project defaults to **`openai/gpt-oss-120b`**; change it with `GROQ_MODEL` in `.env` (current list: https://console.groq.com/docs/models).

---

## Your Documents

| Option | How |
|--------|-----|
| **Text files** (default) | Put multiple `.txt` files in `data/`. 4 sample files about RAG are included. |
| **PDF** | Put `.pdf` files in `data/` (PyPDFLoader, one document per page, page numbers shown in sources). |
| **Both** | `.txt` and `.pdf` files can be mixed in `data/` (subfolders are scanned too). |
| **CSV** | Set `DOC_SOURCE=csv` in `.env`. `product_reviews_dataset.csv` is found in this folder or in `GenAI/` (or set `DATASET_PATH`); each row becomes one document. |

The Task 9 test questions are written for the sample `.txt` files. With your own documents, edit the questions at the top of `task9_multi_turn_testing.py`.

---

## Run the Tasks (from the project folder)

| Task | Needs API key? | Command |
|------|:---:|---------|
| 1 | no | `python "PART 1 — Document Ingestion for RAG/task1_load_documents.py"` |
| 2 | no | `python "PART 1 — Document Ingestion for RAG/task2_split_documents.py"` |
| 3 | no | `python "PART 2 — Vector Store & Retriever/task3_create_embeddings.py"` |
| 4 | no | `python "PART 2 — Vector Store & Retriever/task4_vector_store_retriever.py"` |
| 5 | no | `python "PART 3 — Prompt with Message History/task5_rag_prompt_template.py"` |
| 6 | yes | `python "PART 4 — Q&A RAG Chain with Message History/task6_build_rag_chain.py"` |
| 7 | yes | `python "PART 4 — Q&A RAG Chain with Message History/task7_maintain_message_history.py"` |
| 8 | part B only | `python "PART 4 — Q&A RAG Chain with Message History/task8_trim_chat_history.py"` |
| 9 | yes | `python "PART 5 — Testing the Conversational RAG Bot/task9_multi_turn_testing.py"` |
| 10 (CLI) | yes | `python "PART 6 — Mini Project Conversational RAG Assistant/task10_final_chatbot.py"` |
| 10 (UI) | yes | `streamlit run "PART 6 — Mini Project Conversational RAG Assistant/task10_streamlit_app.py"` |
| 11 | - | read `PART 6 — .../task11_Observations_and_Insights.md` |

CLI commands: `/history` `/sources` `/reset` `/help` `/exit`

---

## How It Works

```
User question
   |
   |  (follow-up?) condense step: rewrite "Explain more" into a standalone question using the history
   v
Retriever (FAISS, top-k) ---> Context
                                 |
   System rules  +  MessagesPlaceholder("chat_history")  +  Human question
                                 v
                               Groq LLM ---> Answer ---> stored as HumanMessage + AIMessage
```

1. **Ingest:** loaders create `Document`s; `RecursiveCharacterTextSplitter` (700 chars, 100 overlap) makes chunks; embeddings go into FAISS.
2. **Prompt (Task 5):** `ChatPromptTemplate` = system message (answer only from context, say *"I don't know"* otherwise) + `MessagesPlaceholder("chat_history")` + human message.
3. **Chain (Task 6):** `question -> retriever -> context -> prompt -> LLM -> StrOutputParser`, built with LCEL in `app/rag_chain.py`.
4. **History (Task 7):** after every successful answer, the user and AI messages are stored and passed to the prompt on the next turn.
5. **Trimming (Task 8):** after every turn the oldest messages are removed using `trim_messages`, by message count (default: last 6) or approximate token length. The history always starts with a human message.
6. **Grounding:** history is used only to understand the question, never as a source of facts. Answers cite the source files.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM |
| `GROQ_REASONING_EFFORT` | `low` | Only for `openai/gpt-oss-*` (`low`/`medium`/`high`) |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.1` / `1024` | Keep tokens generous for reasoning models |
| `DOC_SOURCE` | `files` | `files` (.txt/.pdf in `data/`) or `csv` |
| `DATA_DIR` / `DATASET_PATH` | auto | Custom documents folder / CSV location |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `100` | Chunking |
| `TOP_K` | `4` | Chunks retrieved per question |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embeddings |
| `HISTORY_TRIM_MODE` | `messages` | `messages` or `tokens` |
| `MAX_HISTORY_MESSAGES` / `MAX_HISTORY_TOKENS` | `6` / `800` | Trimming limits |
| `CONDENSE_QUESTIONS` | `true` | Rewrite follow-ups before retrieval (one extra LLM call per follow-up) |
| `LOG_LEVEL` | `INFO` | Logging |

---

## Troubleshooting

- **`GROQ_API_KEY is not set`:** create `.env` from `.env.example`.
- **`Could not load embedding model`:** run `pip install -r requirements.txt` and check your internet connection for the first download.
- **`No .txt or .pdf files found`:** add documents to `data/` or set `DATA_DIR`.
- **Empty-answer error:** increase `LLM_MAX_TOKENS` (reasoning models use part of the budget for thinking).
- **A PDF gives no text:** it is probably a scanned image; use a text-based PDF or run OCR first.
- **Changed documents but answers look old:** delete the `vectorstore/` folder (it normally rebuilds by itself).
- **Follow-ups answered with "I don't know":** the topic may have been trimmed from history; raise `MAX_HISTORY_MESSAGES`.
