"""
PART 4 - Task 6 (optional): Streamlit chat UI for the stateful support chatbot.

    streamlit run PART4_Mini_Project/task6_streamlit_app.py

The page only shows the conversation; all logic (history, trimming, catalog) is in the modules of the project.
The sidebar changes the memory limit and shows what the model currently remembers.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st

import config  # loads .env
import models
from support_bot import SupportBot

st.set_page_config(page_title="CineStream Support", page_icon=None)
st.title("CineStream Support")
st.caption(f"Stateful chatbot with trimmed history  |  model: {models.provider_label()}")

# ---- sidebar: memory settings
limit = st.sidebar.slider("Messages the bot remembers", min_value=2, max_value=20, value=config.MAX_HISTORY_MESSAGES, step=2,
                          key="memory_limit")
if st.sidebar.button("New conversation", key="reset_button"):
    st.session_state.pop("bot", None)
    st.session_state.pop("shown", None)

# ---- create the bot once per browser session
if "bot" not in st.session_state:
    try:
        st.session_state.bot = SupportBot(models.get_llm(), max_messages=limit)
        st.session_state.shown = []                       # what is displayed: (role, text)
    except models.ModelNotConfigured as error:
        st.error(f"No LLM available.\n\n{error}")
        st.stop()
bot = st.session_state.bot
bot.bot.max_messages = limit                              # the slider can change the limit between turns

# ---- show the conversation so far
for role, text in st.session_state.shown:
    with st.chat_message(role):
        st.write(text)

# ---- new question
question = st.chat_input("Ask about your plan, billing or a movie")
if question:
    st.session_state.shown.append(("user", question))
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(bot.stream(question))
        except Exception as error:
            answer = models.explain_error(error)
            st.error(answer)
    st.session_state.shown.append(("assistant", answer))

# ---- sidebar: what the model remembers
st.sidebar.markdown("---")
st.sidebar.write(f"Model memory: **{len(bot.history)}** messages (limit {limit})")
st.sidebar.write(f"Full transcript: {len(bot.log)} messages")
st.sidebar.write("Movie in focus: " + (", ".join(m["title"] for m in bot.active_movies) or "none"))
with st.sidebar.expander("Messages the model can see"):
    for message in bot.history.messages:
        st.write(("You: " if message.type == "human" else "Bot: ") + " ".join(message.content.split())[:120])
