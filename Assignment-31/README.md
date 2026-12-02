# GenAI Assignment 31 – Conversational PDF Q&A Chatbot with Message History

A **RAG chatbot over PDF documents** built with **LangChain** that remembers the conversation and answers follow-ups such as
"What is its runtime?" or "Explain more". Answers come **only** from the retrieved PDF text; otherwise the bot says
"I don't know". No fine-tuning. Works with **OpenAI** (cloud) or **Ollama** (free, local) – chosen in `.env`.

## Folder structure

```
GenAI_Task(31)Nikunj/
├── data/
│   ├── Movie_recommendation.csv                      source data
│   └── pdfs/*.pdf                                    8 PDFs (about 100 pages), made from the CSV by prepare_data.py
├── PART1_PDF_Ingestion/
│   ├── task1_load_pdf_documents.py          Task 1  – PyPDFLoader, number of pages, sample page
│   └── task2_split_documents.py             Task 2  – RecursiveCharacterTextSplitter (chunk_size, chunk_overlap)
├── PART2_Embeddings_Vector_Store/
│   ├── task3_create_embeddings.py           Task 3  – embeddings (OpenAI or Ollama)
│   └── task4_vectorstore_retriever.py       Task 4  – FAISS store + retriever
├── PART3_Conversational_Prompt/
│   └── task5_rag_prompt_template.py         Task 5  – system message + MessagesPlaceholder + human message
├── PART4_Conversational_RAG_Chain/
│   ├── task6_build_rag_chain.py             Task 6  – Question → Retriever → Context → Prompt + History → LLM → Answer
│   ├── task7_maintain_message_history.py    Task 7  – store user + AI messages, inject with MessagesPlaceholder
│   └── task8_trimming_chat_history.py       Task 8  – trim by number of messages / by tokens
├── PART5_Multi_Turn_Testing/
│   └── task9_followup_qa_testing.py         Task 9  – initial question, follow-up, clarification + checks
├── PART6_Mini_Project_PDF_Chatbot/
│   ├── task10_pdf_chatbot.py                Task 10 – chatbot (demo / --interactive / --question / --pdf)
│   ├── task10_streamlit_app.py              Task 10 – optional Streamlit chat UI (can upload your own PDF)
│   └── task11_observations_insights.md      Task 11 – four short answers
├── config.py  models.py  ingestion.py  prompts.py  rag.py  history.py  simulated.py  prepare_data.py   (shared code)
├── run_all.py        runs Tasks 1–10 in order
├── requirements.txt  .env.example  .gitignore
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env            # OpenAI: put your key after OPENAI_API_KEY=
```
Free local option instead of OpenAI: install Ollama, run `ollama pull llama3` and `ollama pull nomic-embed-text`, and set
`LLM_PROVIDER=ollama` in `.env`. The key stays in `.env` (ignored by Git) and is never printed. Default OpenAI chat model:
`gpt-6-luna` (change with `OPENAI_CHAT_MODEL=`), embeddings `text-embedding-3-small`.

## Running

```bash
python run_all.py                                                          # Tasks 1-10 (Tasks 1, 2, 5 and 8A/B need no LLM)
python PART1_PDF_Ingestion/task1_load_pdf_documents.py                     # or any single task
python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py                # scripted demo with follow-ups
python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py --interactive  # your own questions (/history /sources /reset /exit)
python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py --pdf my.pdf --interactive   # chat with your own PDF
streamlit run PART6_Mini_Project_PDF_Chatbot/task10_streamlit_app.py       # Streamlit chat UI
```
The first run that needs embeddings builds the FAISS index (364 chunks) and saves it in `vectorstores/`; later runs load it.
It is rebuilt automatically when the PDFs, the embedding model or the chunk settings change (`task4 ... --rebuild` forces it).

## How it works

1. **PDFs → pages → chunks:** `PyPDFLoader` gives one Document per page; text is cleaned and split into chunks of 1200 characters
   (overlap 150). Every chunk keeps its file, page and movie title, shown as the source of an answer.
2. **Embeddings → FAISS → retriever** (top-4 similarity search).
3. **Prompt (Task 5):** system rules ("answer ONLY from the PDF context, otherwise say I don't know") + `MessagesPlaceholder("chat_history")` + the question.
4. **Conversational chain (`rag.py`):** a follow-up is first **rewritten into a standalone question** using the history
   ("What is its runtime?" → "... of Avatar"), then retrieved, then answered with context + history. Task 6 shows why: searching with the raw follow-up finds the wrong chunks.
5. **Memory (Tasks 7–8):** the user and AI messages are stored after every turn; the oldest are dropped by message count (8) and approximate tokens (1500), never leaving an orphaned AI reply. Change the limits with `MAX_HISTORY_MESSAGES` / `MAX_HISTORY_TOKENS` in `.env`.

## Tasks

| Task | What it does |
|---|---|
| 1 | Loads the 8 PDFs with `PyPDFLoader`; prints number of PDFs/pages, a table and a sample page. |
| 2 | `RecursiveCharacterTextSplitter(1200/150)`; chunk count, size statistics, sample chunks with metadata. |
| 3 | Embeds sample chunks, prints the dimension and cosine similarities, checks the closest chunk. |
| 4 | Builds or loads the FAISS store, 4 retrieval checks with scores, reload check. |
| 5 | Shows and checks the RAG prompt (offline checks), then sends an answerable and an unanswerable question. |
| 6 | The chain from the assignment; shows its weakness with follow-ups (needs history rewriting). |
| 7 | `ConversationalRAG`: stores messages, injects the history, shows the standalone question and sources per turn. |
| 8 | Trim functions (count/tokens), bounded request size with a simulated model, and the effect on a real answer. |
| 9 | 2 scenarios × 3 turns: keyword, right-source, context-preserved and LLM-judge "grounded" checks; 2 unknown questions; with/without rewriting. |
| 10 | Final chatbot: CLI and Streamlit chat UI with sources, history and PDF upload. |
| 11 | Written answers in `task11_observations_insights.md`. |

## Testing notes (honest)

The code was run end to end in a sandbox with **no real OpenAI key, no internet and no Ollama**, against a small local
stand-in for the OpenAI API (embeddings and chat, including streaming; the Streamlit app through `streamlit.testing`).
That verified: PDF loading/splitting on the real PDFs, FAISS build/save/load, the prompt, history storing and trimming,
question rewriting, the CLI, the Streamlit app, `--pdf`, and the error messages (no key, wrong key, Ollama not running,
unknown provider, unreadable PDF). It did **not** verify real model behaviour. The stand-in is a crude rule-based model, so
its "PASS"es (especially the LLM-judge "grounded" checks, where the stand-in always says YES) prove the wiring, not answer
quality. Real retrieval ranking and answer quality will differ with real models; if a Task 9 check says FAIL, read the answer first,
since a different wording can fail a keyword check.

## Troubleshooting

- **OPENAI_API_KEY is not set** → create `.env` from `.env.example`, or use `LLM_PROVIDER=ollama`.
- **Model not found / temperature error** → set `OPENAI_CHAT_MODEL`; leave `OPENAI_TEMPERATURE` empty.
- **Cannot reach Ollama / model not pulled** → start Ollama; `ollama pull llama3` and `ollama pull nomic-embed-text`.
- **Switched provider and results look odd** → the index is per provider and rebuilt automatically; `task4 ... --rebuild` forces it.
- **PDF has no text** (scanned images) → needs OCR first; the loader skips empty pages and says so if nothing is left.
- **Regenerate the PDFs** → `pip install reportlab`, then `python prepare_data.py`.
