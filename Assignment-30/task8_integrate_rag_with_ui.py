"""Task 8: Integrate the RAG Backend with the UI.

On every user query:
  1. Retrieve the relevant document chunks (FAISS)
  2. Generate the answer with ChatGroq
  3. Display it in chat format

Run from the project root:
    streamlit run "PART 4 — Streamlit UI/task8_integrate_rag_with_ui.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app.history import ChatSession  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.rag_chain import AssistantError, ConversationalRAG  # noqa: E402
from app.streamlit_helpers import (  # noqa: E402
    build_kb_from_uploads,
    format_sources,
    load_llm,
    payload_key,
    uploads_to_payload,
)
from app.vector_store import VectorStoreError  # noqa: E402

st.set_page_config(page_title="Task 8 - RAG + UI", page_icon=":books:")
st.title("Task 8: Chat with your documents")

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF or text files", type=["pdf", "txt"], accept_multiple_files=True)

payload = uploads_to_payload(files) if files else ()
if not payload:
    st.info("Upload one or more PDF or text files in the sidebar to start.")
    st.stop()

try:
    llm = load_llm()
    kb, file_errors = build_kb_from_uploads(payload)
except (LLMConfigError, VectorStoreError) as exc:
    st.error(str(exc))
    st.stop()

for problem in file_errors:
    st.warning(problem)
if kb is None:
    st.error("None of the uploaded files contained readable text.")
    st.stop()

# A new set of files starts a new conversation.
key = payload_key(payload)
if st.session_state.get("kb_key") != key:
    st.session_state.kb_key = key
    st.session_state.messages = []
    st.session_state.session = ChatSession(session_id="task8")

with st.sidebar:
    st.success(f"{kb.num_documents} document(s) -> {kb.num_chunks} chunks indexed")

bot = ConversationalRAG(kb.make_retriever(), llm, session=st.session_state.session)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for line in message["sources"]:
                    st.markdown(line)

if prompt := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents ..."):
                response = bot.ask(prompt)  # 1) retrieve relevant chunks  2) ChatGroq answers from them
        except (ValueError, AssistantError) as exc:
            st.error(str(exc))
            st.session_state.messages.pop()
        else:
            st.session_state.messages.append(
                {"role": "assistant", "content": response.answer, "sources": format_sources(response.sources)}
            )
            st.rerun()
