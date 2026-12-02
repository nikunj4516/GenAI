"""
PART 3 - Task 8 (Streamlit version): Simple Q&A chatbot app

  * a chat box for the questions
  * a sidebar radio button to choose OpenAI or Ollama (can be changed between questions)
  * answers shown as chat messages, with the model name and the response time

Run:  streamlit run PART3_Unified_QA_App/task8_streamlit_app.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import streamlit as st

import models
from qa import Conversation

st.set_page_config(page_title="Q&A Chatbot", page_icon="💬")
st.title("💬 Q&A Chatbot")

if "chat" not in st.session_state:
    st.session_state.chat = Conversation("openai")
    st.session_state.shown = []                 # [(role, text, caption)] for display

chat = st.session_state.chat

with st.sidebar:
    st.header("Model")
    choice = st.radio("Choose the model", ["OpenAI (cloud)", "Ollama (local)"], key="model_choice")
    model_type = "openai" if choice.startswith("OpenAI") else "ollama"
    st.caption(f"Using: {models.label(model_type)}")
    ok, reason = models.is_available(model_type)
    if not ok:
        st.warning(reason)
    if st.button("Clear conversation"):
        chat.reset()
        st.session_state.shown = []
        st.rerun()
    st.caption("The conversation memory is shared, so you can switch the model between questions.")

for role, text, caption in st.session_state.shown:
    with st.chat_message(role):
        st.write(text)
        if caption:
            st.caption(caption)

question = st.chat_input("Ask a question...")
if question:
    st.session_state.shown.append(("user", question, None))
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner(f"{models.label(model_type)} is thinking..."):
                answer = chat.ask(question, model_type=model_type)
            caption = f"{models.label(model_type)} · {chat.last_seconds:.1f}s"
            st.write(answer)
            st.caption(caption)
            st.session_state.shown.append(("assistant", answer, caption))
        except models.ModelNotConfigured as error:
            st.error(str(error))
        except Exception as error:
            st.error(models.explain_error(error))
