"""Task 10: Final ChatGroq RAG App (Streamlit).

  * Loads documents dynamically (upload PDF / text files, or use the sample documents)
  * Responds quickly with Groq: streaming answers + timings under every reply
  * Maintains conversation history (follow-ups work; oldest turns are trimmed)
  * Handles errors gracefully (bad files, missing key, rate limits, empty questions)
  * Grounded: answers come only from the documents and show their sources

Run from the project root:
    streamlit run "PART 6 — Mini Project Deliverable/task10_final_chatgroq_rag_app.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError  # noqa: E402
from app.history import ChatSession  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.logger import get_logger  # noqa: E402
from app.rag_chain import AssistantError, ConversationalRAG  # noqa: E402
from app.streamlit_helpers import (  # noqa: E402
    build_kb_from_samples,
    build_kb_from_uploads,
    format_sources,
    load_llm,
    payload_key,
    uploads_to_payload,
)
from app.vector_store import VectorStoreError  # noqa: E402

logger = get_logger("streamlit_app")

st.set_page_config(page_title="Groq RAG Chatbot", page_icon=":zap:")

SAMPLE_QUESTIONS = [
    "What is an LPU and why does Groq use it?",
    "Why does Streamlit need session state for a chatbot?",
    "How can I reduce hallucinations in a RAG chatbot?",
]

st.title("Groq RAG Chatbot")
st.caption("Ask questions about your documents. Answers come only from your files and stream in real time.")

# --- session state -----------------------------------------------------------------------
st.session_state.setdefault("messages", [])      # what is displayed
st.session_state.setdefault("session", ChatSession(session_id="streamlit"))  # what the bot remembers
st.session_state.setdefault("kb_key", None)

# --- sidebar: dynamic document loading ------------------------------------------------------
with st.sidebar:
    st.header("1. Documents")
    files = st.file_uploader(
        "Upload PDF or text files", type=["pdf", "txt"], accept_multiple_files=True,
        help=f"Up to {config.MAX_UPLOAD_MB} MB per file. Scanned (image-only) PDFs need OCR first.",
    )
    use_samples = False
    if not files:
        use_samples = st.toggle("Use the sample documents", value=False,
                                help="Four short articles about Groq, RAG, Streamlit and grounding.")

# --- build the knowledge base (cached) --------------------------------------------------------
kb, kb_key, file_errors = None, None, ()
try:
    llm = load_llm()
    if files:
        payload = uploads_to_payload(files)
        kb, file_errors = build_kb_from_uploads(payload)
        kb_key = payload_key(payload)
    elif use_samples:
        kb, kb_key = build_kb_from_samples(), "samples"
except LLMConfigError as exc:
    st.error(f"{exc}")
    st.stop()
except (VectorStoreError, DocumentLoadError) as exc:
    st.error(f"Could not prepare the documents: {exc}")
    kb = None
except Exception as exc:  # last line of defence: the app must never show a stack trace
    logger.exception("Unexpected error while preparing documents")
    st.error(f"Unexpected error while preparing the documents ({type(exc).__name__}). Please try again.")
    kb = None

for problem in file_errors:
    st.warning(problem)
if files and kb is None and not file_errors:
    st.error("None of the uploaded files contained readable text.")

# A different set of documents starts a new conversation.
if st.session_state.kb_key != kb_key:
    had_previous = st.session_state.kb_key is not None
    st.session_state.kb_key = kb_key
    st.session_state.messages = []
    st.session_state.session = ChatSession(session_id="streamlit")
    if had_previous and kb is not None:
        st.toast("New documents loaded - conversation cleared.")

# --- sidebar: settings + status ---------------------------------------------------------------
with st.sidebar:
    st.header("2. Settings")
    top_k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=8, value=config.TOP_K,
                      help="More chunks = more context but a slower, noisier prompt.")
    st.header("Status")
    st.write(f"**Model:** `{config.GROQ_MODEL}`")
    if kb is not None:
        st.write(f"**Documents:** {kb.num_documents} ({kb.num_chunks} chunks)")
        with st.expander("Files"):
            for name in kb.sources:
                st.write(f"- {name}")
    else:
        st.write("**Documents:** none loaded")
    memory = (f"last {config.MAX_HISTORY_MESSAGES} messages" if config.HISTORY_TRIM_MODE == "messages"
              else f"~{config.MAX_HISTORY_TOKENS} tokens")
    st.write(f"**Memory:** {memory} ({len(st.session_state.session)} stored now)")
    if st.button("Clear conversation", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.session_state.session = ChatSession(session_id="streamlit")
        st.rerun()

# --- empty state ------------------------------------------------------------------------------
if kb is None:
    st.info("Upload one or more PDF or text files in the sidebar, or switch on the sample documents, to start chatting.")
    st.chat_input("Load documents to start chatting", disabled=True)
    st.stop()

bot = ConversationalRAG(kb.make_retriever(top_k), llm, session=st.session_state.session)

# --- render history ---------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("searched"):
            st.caption(f"Searched for: _{message['searched']}_")
        if message.get("sources"):
            with st.expander("Sources"):
                for line in message["sources"]:
                    st.markdown(line)
        if message.get("timing"):
            st.caption(message["timing"])

if not st.session_state.messages and kb_key == "samples":
    st.write("Try one of these:")
    for example in SAMPLE_QUESTIONS:
        if st.button(example, key=f"example_{example}"):
            st.session_state.pending = example
            st.rerun()

# --- chat input -------------------------------------------------------------------------------
prompt = st.chat_input("Ask a question about your documents")
if not prompt:
    prompt = st.session_state.pop("pending", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            stream = bot.ask_stream(prompt)
            st.write_stream(stream.chunks())  # answer appears token by token
        except ValueError as exc:                         # empty / too long question
            st.warning(str(exc))
            st.session_state.messages.pop()
        except AssistantError as exc:                     # Groq / network / retrieval problem
            st.error(f"{exc}\n\nYou can try again - your conversation is still here.")
            st.session_state.messages.pop()
        except Exception as exc:                          # never show a stack trace
            logger.exception("Unexpected error while answering")
            st.error(f"Unexpected error ({type(exc).__name__}). Please try again.")
            st.session_state.messages.pop()
        else:
            searched = stream.standalone_question if stream.standalone_question.strip() != prompt.strip() else ""
            st.session_state.messages.append({
                "role": "assistant",
                "content": stream.answer,
                "sources": format_sources(stream.sources),
                "searched": searched,
                "timing": (f"search {stream.search_seconds:.2f}s | first token {stream.first_token_seconds:.2f}s "
                           f"| total {stream.total_seconds:.2f}s"),
            })
            st.rerun()  # re-render from state (also refreshes the sidebar)
