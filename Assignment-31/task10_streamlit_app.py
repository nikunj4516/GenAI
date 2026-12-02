"""
PART 6 - Task 10 (optional): Streamlit chat interface for the conversational PDF chatbot

  * chat box with the conversation shown as messages (the answer streams in word by word)
  * the PDF chunks used for each answer are listed under it ("Sources")
  * sidebar: upload your own PDF (otherwise the 8 movie-guide PDFs of data/pdfs are used), clear the conversation

Run:  streamlit run PART6_Mini_Project_PDF_Chatbot/task10_streamlit_app.py
"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import streamlit as st

import ingestion
import models
from rag import ConversationalRAG

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("📄 Conversational PDF Chatbot")


def make_bot(uploaded):
    """Build the chatbot for the uploaded PDF(s) or for data/pdfs. Raises on problems."""
    llm = models.get_llm()
    if uploaded:
        paths = []
        folder = tempfile.mkdtemp(prefix="pdfchat_")
        for f in uploaded:
            path = os.path.join(folder, os.path.basename(f.name))
            with open(path, "wb") as out:
                out.write(f.getvalue())
            paths.append(path)
        return ConversationalRAG(llm, ingestion.retriever_for_pdfs(paths))
    return ConversationalRAG(llm, ingestion.get_retriever(verbose=False))


with st.sidebar:
    st.header("PDF")
    uploaded = st.file_uploader("Upload your own PDF (optional)", type="pdf", accept_multiple_files=True)
    key = tuple((f.name, f.size) for f in uploaded) if uploaded else ("default",)
    st.caption("Using: " + (", ".join(f.name for f in uploaded) if uploaded else "the 8 movie-guide PDFs (data/pdfs)"))
    st.caption(f"Model: {models.provider_label()}")
    clear = st.button("Clear conversation")

if st.session_state.get("pdf_key") != key:                     # first run, or the PDFs changed: (re)build
    st.session_state.pdf_key = key
    st.session_state.shown = []
    st.session_state.bot = None
    st.session_state.error = None
    try:
        with st.spinner("Reading the PDF(s) and building the search index..."):
            st.session_state.bot = make_bot(uploaded)
    except models.ModelNotConfigured as error:
        st.session_state.error = str(error)
    except (FileNotFoundError, ValueError) as error:
        st.session_state.error = str(error)
    except Exception as error:
        st.session_state.error = models.explain_error(error)

if clear and st.session_state.bot is not None:
    st.session_state.bot.reset()
    st.session_state.shown = []

if st.session_state.error:
    st.error(st.session_state.error)
    st.stop()

bot = st.session_state.bot
for role, text, sources in st.session_state.shown:
    with st.chat_message(role):
        st.write(text)
        if sources:
            st.caption("Sources: " + "; ".join(sources))

question = st.chat_input("Ask a question about the PDF...")
if question:
    st.session_state.shown.append(("user", question, None))
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(bot.stream(question))
            turn = bot.last
            sources = turn.sources[:3] if turn.found else []       # sources only for answers that were found
            if turn.standalone != turn.question:
                st.caption(f"Searched the PDF for: {turn.standalone}")
            if sources:
                st.caption("Sources: " + "; ".join(sources))
            st.session_state.shown.append(("assistant", turn.answer, sources))
        except Exception as error:
            st.error(models.explain_error(error))
