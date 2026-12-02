"""Task 10 (optional): Streamlit chat UI for the Conversational RAG Assistant.

Run from the project root:
    streamlit run "PART 6 — Mini Project Conversational RAG Assistant/task10_streamlit_app.py"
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
from app.rag_chain import AssistantError, ConversationalRAG, build_components  # noqa: E402
from app.vector_store import VectorStoreError  # noqa: E402

st.set_page_config(page_title="Document Q&A Assistant", page_icon=":books:", layout="centered")


@st.cache_resource(show_spinner="Loading documents, embeddings and model ...")
def load_components():
    """Expensive parts are built once and shared by all browser sessions."""
    return build_components()


def new_bot(retriever, llm) -> ConversationalRAG:
    return ConversationalRAG(retriever, llm, session=ChatSession(session_id="streamlit"))


st.title("Document Q&A Assistant")
st.caption("Answers come only from your documents. Ask follow-up questions - the assistant remembers the conversation.")

try:
    retriever, llm, store = load_components()
except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
    st.error(str(exc))
    st.stop()

if "bot" not in st.session_state:
    st.session_state.bot = new_bot(retriever, llm)
    st.session_state.messages = []  # what is displayed (the bot keeps its own trimmed memory)

with st.sidebar:
    st.header("Settings")
    st.write(f"**Model:** `{config.GROQ_MODEL}`")
    st.write(f"**Indexed chunks:** {store.index.ntotal}")
    memory = (f"last {config.MAX_HISTORY_MESSAGES} messages" if config.HISTORY_TRIM_MODE == "messages"
              else f"~{config.MAX_HISTORY_TOKENS} tokens")
    st.write(f"**Memory:** {memory}")
    st.write(f"**Messages remembered now:** {len(st.session_state.bot.session)}")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.bot = new_bot(retriever, llm)
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("searched"):
            st.caption(f"Searched for: _{message['searched']}_")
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
            with st.spinner("Thinking ..."):
                response = st.session_state.bot.ask(prompt)
        except (ValueError, AssistantError) as exc:
            st.error(str(exc))
            st.session_state.messages.pop()  # the failed question was not stored by the bot either
        else:
            source_lines = []
            for doc in response.sources:
                page = doc.metadata.get("page")
                where = doc.metadata["source"] + (f", page {page + 1}" if isinstance(page, int) else "")
                source_lines.append(f"**{where}** - {' '.join(doc.page_content.split())[:200]}...")
            searched = response.standalone_question if response.standalone_question.strip() != prompt.strip() else ""
            st.session_state.messages.append(
                {"role": "assistant", "content": response.answer, "sources": source_lines, "searched": searched}
            )
            st.rerun()  # re-render from state (also refreshes the sidebar counter)
