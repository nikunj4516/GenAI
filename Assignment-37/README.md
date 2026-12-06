# Assignment 37: PDF Query RAG with AstraDB (DataStax)

Ask questions about a PDF. The PDF is split into chunks, embedded, and stored in **AstraDB** (a cloud vector database). Questions retrieve the best chunks from AstraDB, and an LLM writes an answer **only from those chunks**, with page numbers. Out-of-context questions get "I don't know".

```
PDF -> Splitter -> Embeddings -> AstraDB -> Retriever -> LLM -> Answer
```

**Stack:** LangChain · `langchain-astradb` (`AstraDBVectorStore`) + `astrapy` · HuggingFace `all-MiniLM-L6-v2` embeddings (384 dimensions, local) · Groq `ChatGroq` · Streamlit.

---

## Project Structure

```
GenAI/
└── GenAI_Task(37)Nikunj/
    ├── PART 1 — Getting Started with AstraDB/
    │   ├── task1_astradb_setup_guide.md          (create account, database, token, endpoint)
    │   └── task1_check_credentials.py            (checks the format of your .env values)
    ├── PART 2 — Connect LangChain with AstraDB/
    │   └── task2_connect_and_verify.py
    ├── PART 3 — Load & Split PDF Document/
    │   └── task3_load_and_split_pdf.py
    ├── PART 4 — Store Embeddings in AstraDB/
    │   └── task4_store_embeddings.py
    ├── PART 5 — PDF Query RAG Application/
    │   ├── task5a_pdf_query_rag_cli.py           (command-line chat)
    │   └── task5b_streamlit_app.py               (web app with session state)
    ├── PART 6 — Testing & Validation/
    │   ├── task6_test_rag.py
    │   └── Observations_and_Insights.md
    ├── app/                                      <- shared code used by every task
    │   ├── config.py        (env vars, settings)
    │   ├── logger.py        (console + logs/app.log)
    │   ├── astra.py         (credentials check, connection, vector store, idempotent ingestion)
    │   ├── pdf_loader.py    (PyPDFLoader + splitter + metadata + deterministic ids)
    │   ├── embeddings.py    (HuggingFace embeddings)
    │   ├── llm.py           (ChatGroq factory)
    │   ├── rag.py           (retriever -> prompt -> LLM -> grounded answer)
    │   └── errors.py        (the expected error types)
    ├── data/sample_document.pdf                  <- 5-page sample PDF (replace with your own)
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    └── README.md
```

`logs/` is created automatically. This assignment works on a PDF, so no CSV is used.

---

## Setup

```bash
# 1. Activate your virtual environment (the existing GenAI/.venv works)
#    Windows PowerShell:  ..\.venv\Scripts\Activate.ps1
#    macOS/Linux:         source ../.venv/bin/activate

# 2. Install dependencies (includes langchain-astradb)
pip install -r requirements.txt

# 3. Create your AstraDB database, token and endpoint: follow
#    "PART 1 — Getting Started with AstraDB/task1_astradb_setup_guide.md"

# 4. Fill in the .env file
copy .env.example .env        # Windows
cp .env.example .env          # macOS/Linux
#    ASTRA_DB_APPLICATION_TOKEN=AstraCS:...
#    ASTRA_DB_API_ENDPOINT=https://<DB-ID>-<REGION>.apps.astra.datastax.com
#    GROQ_API_KEY=...   (free at https://console.groq.com/keys)
```

> **Model note:** `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were retired by Groq on **16 Aug 2026**. This project defaults to **`openai/gpt-oss-120b`**; change it with `GROQ_MODEL` (current list: https://console.groq.com/docs/models).

---

## Run the Tasks (from the project folder)

| Task | Needs | Command |
|------|-------|---------|
| 1 | - | read `PART 1 — Getting Started with AstraDB/task1_astradb_setup_guide.md`, then `python "PART 1 — Getting Started with AstraDB/task1_check_credentials.py"` |
| 2 | Astra | `python "PART 2 — Connect LangChain with AstraDB/task2_connect_and_verify.py"` |
| 3 | nothing | `python "PART 3 — Load & Split PDF Document/task3_load_and_split_pdf.py"` |
| 4 | Astra | `python "PART 4 — Store Embeddings in AstraDB/task4_store_embeddings.py"` |
| 5 (CLI) | Astra + Groq | `python "PART 5 — PDF Query RAG Application/task5a_pdf_query_rag_cli.py"` |
| 5 (web) | Astra + Groq | `streamlit run "PART 5 — PDF Query RAG Application/task5b_streamlit_app.py"` |
| 6 | Astra + Groq | `python "PART 6 — Testing & Validation/task6_test_rag.py"` |
| Observations | - | read `PART 6 — Testing & Validation/Observations_and_Insights.md` |

Tasks 3 to 6 use `data/sample_document.pdf` by default. To use your own PDF, pass its path (`python ".../task4_store_embeddings.py" my.pdf`) or set `PDF_PATH` in `.env`. The Task 6 questions are written for the sample PDF, so edit the lists at the top of the script when you change the PDF.

Task 4 options: `--force` (re-embed), `--delete` (remove this PDF's chunks), `--drop-collection` (delete the whole collection, asks for confirmation).

---

## How It Works

**Indexing (done once per PDF)**
1. `PyPDFLoader` loads the PDF page by page; `RecursiveCharacterTextSplitter` makes chunks (800 characters, 150 overlap).
2. Each chunk gets clean metadata (`source`, `page`, `total_pages`, `doc_id`, `chunk_index`, `start_index`) and a **deterministic id** `<doc_id>-<index>`.
3. `AstraDBVectorStore` embeds the chunks and stores them. The collection `pdf_query_rag` is created automatically with the dimension of the embedding model.

**Idempotent and persistent:** `doc_id` is a hash of the file content + chunk settings + embedding model. If those exact chunks are already in AstraDB, ingestion is **skipped** (nothing is embedded again, even after a restart). A partial copy is repaired, and re-ingesting never creates duplicates.

**Querying**
1. The question is embedded; the retriever asks AstraDB for the top-k (default 4) chunks, filtered by `doc_id`, so one collection can hold many PDFs without mixing them.
2. The chunks are put in a strict prompt: answer only from the excerpts, otherwise reply *"I don't know. I could not find that in the PDF."*
3. The answer is shown with the page numbers used. If nothing is stored for the PDF, the app refuses without calling the LLM.

**Streamlit app and session state:** `st.session_state` holds the chat history, the currently indexed PDF and the "removed" flag. A new PDF starts a new chat; reopening the app re-uses what is already stored in AstraDB. The sidebar can remove a PDF from AstraDB.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `ASTRA_DB_APPLICATION_TOKEN` | (required) | Application token, starts with `AstraCS:` |
| `ASTRA_DB_API_ENDPOINT` | (required) | `https://<DB-ID>-<REGION>.apps.astra.datastax.com` |
| `ASTRA_DB_KEYSPACE` | database default | Only if you do not use the default keyspace |
| `ASTRA_COLLECTION` | `pdf_query_rag` | Collection name (letters, digits, underscores) |
| `GROQ_API_KEY` | (required for Tasks 5-6) | Groq key |
| `GROQ_MODEL` / `GROQ_REASONING_EFFORT` | `openai/gpt-oss-120b` / `low` | LLM |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.1` / `1024` | Keep tokens generous for reasoning models |
| `PDF_PATH` | `data/sample_document.pdf` | PDF for the command-line tasks |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunking |
| `TOP_K` | `4` | Chunks retrieved per question (the app has a slider) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embeddings (384 dimensions) |
| `MAX_UPLOAD_MB` | `25` | Upload limit in the app |

> **Important:** a collection's vector dimension is fixed when it is created. If you change `EMBEDDING_MODEL` to one with a different dimension, set `ASTRA_COLLECTION` to a **new name**.

---

## Troubleshooting

- **"ASTRA_DB_APPLICATION_TOKEN is not set / should start with AstraCS:":** copy the *Application Token*, not the Client ID or Secret. Run Task 1's check script.
- **"Could not connect to AstraDB":** check the endpoint URL, that the database is **Active** (resume it in the Astra console if hibernated), and your internet connection.
- **Permission errors when creating the collection:** create the token with the *Database Administrator* role.
- **Dimension mismatch error:** you changed the embedding model; use a new `ASTRA_COLLECTION` (see above).
- **"The PDF has no extractable text":** it is a scanned PDF; run OCR first.
- **First run is slow:** the embedding model (about 90 MB) downloads once, and a new PDF is embedded once. Later runs reuse both.
- **Empty-answer error:** increase `LLM_MAX_TOKENS`.
- **Clean up:** `task4_store_embeddings.py --delete` removes one PDF's chunks; `--drop-collection` removes everything.
