"""Task 5 (web app): PDF Query RAG with a Streamlit chat interface.

  * Upload a PDF (or use the sample PDF): it is split, embedded and stored in AstraDB ONCE
    (the same PDF is never embedded twice, even after a restart)
  * st.session_state keeps the chat history and the currently indexed PDF
  * Answers are grounded in the PDF, show their page numbers, and say "I don't know" otherwise

Run from the project root:
    streamlit run "PART 5 — PDF Query RAG Application/task5b_streamlit_app.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app import config  # noqa: E402
from app.astra import count_chunks, delete_document, ensure_indexed, get_vector_store, verify_connection  # noqa: E402
from app.embeddings import get_embeddings  # noqa: E402
from app.errors import SETUP_ERRORS  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.pdf_loader import prepare_pdf_bytes  # noqa: E402
from app.rag import PDFQueryRAG, RAGError  # noqa: E402

st.set_page_config(page_title="PDF Query RAG (AstraDB)", page_icon=":page_facing_up:")

SAMPLE_QUESTIONS = [
    "What is Astra DB built on?",
    "How many dimensions does all-MiniLM-L6-v2 produce?",
    "How does the project avoid storing duplicate chunks?",
]


# --- cached resources (built once per server process) --------------------------------------------
@st.cache_resource(show_spinner="Connecting to AstraDB ...")
def connect():
    return verify_connection()


@st.cache_resource(show_spinner="Loading the embedding model ...")
def load_store():
    return get_vector_store(get_embeddings())


@st.cache_resource(show_spinner="Connecting to the language model ...")
def load_llm():
    return get_llm()


@st.cache_resource(show_spinner="Reading and splitting the PDF ...", max_entries=3)
def prepare(name: str, data: bytes):
    return prepare_pdf_bytes(name, data)


st.title("PDF Query RAG")
st.caption("Ask questions about a PDF. Its embeddings are stored in AstraDB, and answers come only from the PDF.")

# --- session state ---------------------------------------------------------------------------------
st.session_state.setdefault("messages", [])      # chat transcript
st.session_state.setdefault("doc", None)         # info about the PDF that is currently indexed
st.session_state.setdefault("removed_doc", None)  # doc_id the user removed from AstraDB

# --- AstraDB connection ----------------------------------------------------------------------------
try:
    info = connect()
except SETUP_ERRORS as exc:
    st.error(f"AstraDB is not ready:\n\n{exc}")
    st.stop()

# --- sidebar: choose the PDF ------------------------------------------------------------------------
with st.sidebar:
    st.header("1. PDF")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], help=f"Up to {config.MAX_UPLOAD_MB} MB. Scanned PDFs need OCR first.")
    use_sample = False
    if uploaded is None:
        use_sample = st.toggle("Use the sample PDF", value=False, help="A 5-page guide about vector databases and RAG.")

source = None
if uploaded is not None:
    source = (uploaded.name, uploaded.getvalue())
elif use_sample:
    try:
        source = (config.PDF_PATH.name, config.PDF_PATH.read_bytes())
    except OSError as exc:
        st.error(f"The sample PDF could not be read ({exc}).")

# --- index the PDF in AstraDB (only when it is new) ----------------------------------------------------
prepared = None
if source is not None:
    try:
        prepared = prepare(*source)
        store = load_store()
        if prepared.doc_id == st.session_state.removed_doc:
            st.info("This PDF was removed from AstraDB. Click the button to index it again.")
            if st.button("Index it again"):
                st.session_state.removed_doc = None
                st.rerun()
            prepared = None
        elif st.session_state.doc is None or st.session_state.doc["doc_id"] != prepared.doc_id:
            with st.spinner("Embedding the PDF and storing it in AstraDB (first time only) ..."):
                result = ensure_indexed(store, prepared)
            st.session_state.doc = {"doc_id": prepared.doc_id, "name": prepared.name, "pages": prepared.pages,
                                    "chunks": result.chunks, "reused": result.skipped}
            st.session_state.messages = []  # a different PDF starts a new conversation
    except SETUP_ERRORS as exc:
        st.error(str(exc))
        prepared = None
        st.session_state.doc = None
elif st.session_state.doc is not None:
    st.session_state.doc = None  # the PDF was removed from the uploader
    st.session_state.messages = []

doc = st.session_state.doc if prepared is not None else None

# --- sidebar: status and settings ------------------------------------------------------------------------
with st.sidebar:
    st.header("2. Status")
    st.write(f"**AstraDB:** connected ({len(info.collections)} collection(s))")
    st.write(f"**Collection:** `{config.ASTRA_COLLECTION}`")
    st.write(f"**Model:** `{config.GROQ_MODEL}`")
    if doc:
        st.write(f"**PDF:** {doc['name']} ({doc['pages']} pages)")
        st.write(f"**Chunks in AstraDB:** {doc['chunks']}")
        st.caption("Reused from AstraDB, nothing was embedded." if doc["reused"] else "Newly embedded and stored.")
    top_k = st.slider("Chunks to retrieve (k)", 1, 8, config.TOP_K)
    if doc and st.button("Remove this PDF from AstraDB", use_container_width=True):
        try:
            deleted = delete_document(load_store(), doc["doc_id"])
            st.session_state.removed_doc = doc["doc_id"]
            st.session_state.doc = None
            st.session_state.messages = []
            st.toast(f"Deleted {deleted} chunk(s).")
            st.rerun()
        except SETUP_ERRORS as exc:
            st.error(str(exc))
    if st.button("Clear chat", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

# --- empty state ------------------------------------------------------------------------------------------------
if doc is None:
    st.info("Upload a PDF in the sidebar, or switch on the sample PDF, to start asking questions.")
    st.chat_input("Load a PDF to start", disabled=True)
    st.stop()

try:
    llm = load_llm()
except LLMConfigError as exc:
    st.error(str(exc))
    st.stop()

rag = PDFQueryRAG(load_store(), llm, doc_id=doc["doc_id"], k=top_k)

# --- chat -------------------------------------------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"Sources (pages {message['pages']})"):
                for line in message["sources"]:
                    st.markdown(line)
        if message.get("meta"):
            st.caption(message["meta"])

if not st.session_state.messages and doc["name"] == config.PDF_PATH.name:
    st.write("Try one of these:")
    for example in SAMPLE_QUESTIONS:
        if st.button(example, key=f"example_{example}"):
            st.session_state.pending = example
            st.rerun()

prompt = st.chat_input("Ask a question about the PDF")
if not prompt:
    prompt = st.session_state.pop("pending", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the PDF ..."):
                answer = rag.ask(prompt)
        except ValueError as exc:
            st.warning(str(exc))
            st.session_state.messages.pop()
        except RAGError as exc:
            st.error(f"{exc}\n\nPlease try again.")
            st.session_state.messages.pop()
        except Exception as exc:  # never show a stack trace
            st.error(f"Unexpected error ({type(exc).__name__}). Please try again.")
            st.session_state.messages.pop()
        else:
            pages = sorted({d.metadata["page"] + 1 for d in answer.sources})
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer.answer,
                "pages": ", ".join(map(str, pages)) or "none",
                "sources": [
                    f"**Page {d.metadata['page'] + 1}** - {' '.join(d.page_content.split())[:220]}..."
                    for d in answer.sources
                ],
                "meta": f"{answer.latency_seconds:.1f}s | {len(answer.sources)} chunks retrieved",
            })
            st.rerun()  # redraw from state
