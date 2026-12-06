# Observations & Insights

## 1. Why AstraDB Is Useful for Production RAG

- **Persistence:** Embeddings live in the database, not in the application's memory. A PDF is embedded once; after a restart or a redeploy it is simply reused (in this project the second run prints "already stored" and embeds nothing).
- **Shared by many instances:** Several app servers, workers or users can search the same data at the same time.
- **Serverless and scalable:** There are no servers to manage; capacity grows with the workload, so the same design works for one PDF or millions of chunks.
- **Metadata filtering inside the database:** One collection can hold many PDFs. Every chunk carries a `doc_id`, and the filter is applied together with the vector search, so answers never mix documents.
- **Documents, metadata and vectors in one place:** No separate store is needed for page numbers, file names or ids.
- **Managed operations:** Backups, availability and security of the service are handled by the provider, and access is controlled by tokens with roles.
- **Idempotent ingestion:** With deterministic chunk ids, re-ingesting the same PDF replaces the old chunks instead of duplicating them.

## 2. Importance of Session State in GenAI Apps

Streamlit runs the whole script again after every click or message, so ordinary Python variables are reset each time. `st.session_state` is what keeps a GenAI app coherent:

- **Chat history:** the conversation stays on screen between questions.
- **The indexed PDF:** the app remembers which PDF is loaded (`doc_id`, name, chunk count), so it does not re-embed or re-check it after every message.
- **User choices:** settings such as the number of retrieved chunks, or a "removed" flag, survive reruns.
- **Per-user isolation:** each browser session has its own state, so two users never see each other's chat.
- **Cost and speed:** without state (and caching) every message would reload the model and call the database again.

What session state does **not** do: it is lost when the browser tab is closed. Durable data (the embeddings) belongs in AstraDB; session state holds only the temporary conversation.

## 3. Difference Between FAISS and AstraDB

| | FAISS | AstraDB |
|---|-------|---------|
| **What it is** | A library for fast similarity search (by Meta) | A managed, serverless cloud vector database (DataStax) |
| **Where data lives** | In memory; saved to local files only if you do it | In the cloud, persistent by default |
| **Persistence** | You write and load index files yourself | Built in; survives restarts |
| **Sharing** | One process (or files you copy around) | Many applications and users at once |
| **Metadata** | Not built in; you manage it separately | Stored with each document and filterable in the query |
| **Updates / deletes** | Awkward (often rebuild the index) | Insert, replace and delete by id or by metadata filter |
| **Scale** | Limited by one machine's memory | Scales with the service |
| **Setup** | `pip install`, no account, works offline | Account, token and endpoint; needs internet |
| **Latency** | Very low (in-process) | Network round trip per query |
| **Cost** | Free | Free tier, then usage-based |
| **Best for** | Prototypes, notebooks, small local apps | Production apps that need persistence, sharing and filters |

**Observation:** In earlier tasks FAISS was ideal for quick experiments. Moving to AstraDB adds a network call per query and an account to manage, but gives persistence, multi-document filtering and safe re-ingestion, which are the things a real product needs.

## Observations From This Project

- A deterministic `doc_id` (hash of the file, the chunk settings and the embedding model) makes ingestion safe to repeat.
- The vector dimension of a collection is fixed at creation: switching to an embedding model with a different dimension needs a new `ASTRA_COLLECTION`.
- Showing page numbers next to answers lets users verify them in the PDF.
- The strict prompt and a low temperature give "I don't know" for questions the PDF cannot answer.

## Limitations

- Scanned PDFs need OCR before they contain any text.
- Retrieval is plain top-k similarity: a question that needs facts from many pages may only see the top few chunks.
- Each question is answered on its own; this project does not rewrite follow-up questions using chat history.
- Every query needs an internet connection to AstraDB, and a database that is hibernated must be resumed in the Astra console.
