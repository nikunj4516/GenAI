"""Task 7: Build the Streamlit Chat Interface (UI only, no RAG yet).

  1. File uploader (PDF / text)
  2. Chat input box
  3. Chat message display (user and AI)
  4. Session state to store the chat history

The reply here is a placeholder. Task 8 connects the RAG backend.

Run from the project root:
    streamlit run "PART 4 — Streamlit UI/task7_streamlit_chat_interface.py"
"""
import streamlit as st

st.set_page_config(page_title="Task 7 - Chat Interface", page_icon=":speech_balloon:")
st.title("Task 7: Chat Interface")
st.caption("UI skeleton: uploader, chat box, message display and session state. The AI reply is a placeholder.")

# --- 4. session state: survives Streamlit's top-to-bottom reruns ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user" | "assistant", "content": str}

# --- 1. file uploader ----------------------------------------------------------------------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF or text files", type=["pdf", "txt"], accept_multiple_files=True)
    if files:
        for f in files:
            st.write(f"- {f.name} ({f.size / 1024:.1f} KB)")
    else:
        st.info("No files uploaded yet.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- 3. display the stored messages --------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 2. chat input -------------------------------------------------------------------------
if prompt := st.chat_input("Type a message"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    file_count = len(files) if files else 0
    reply = (
        f"(Placeholder reply) I received your message and {file_count} uploaded file(s). "
        "The RAG backend is connected in Task 8."
    )
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
