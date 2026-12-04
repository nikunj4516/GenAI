"""Task 3: Streamlit Math Solver with Session State.

  * st.session_state keeps the conversation history and every previous question and answer
  * the math context is preserved: follow-ups such as "now add 10% to that" or "double it" work,
    because the agent receives the previous problems and the previous result (`ans`)

Run from the project root:
    streamlit run "PART 3 — Session State Streamlit App/task3_streamlit_math_app.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from app import config  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.math_agent import MathAgentError, MathSolver, format_trace, split_answer  # noqa: E402

st.set_page_config(page_title="Text-to-Math Solver", page_icon=":abacus:")

EXAMPLES = [
    "A shirt costs 1,200 rupees and is sold at a 25% discount. What is the sale price?",
    "Solve for x: 3x + 7 = 25",
    "What percentage is 45 of 180?",
]
FOLLOW_UPS = ["Now add 18% GST to that.", "Double that result.", "Subtract 50 from that."]


@st.cache_resource(show_spinner="Connecting to the model ...")
def load_llm():
    return get_llm()


st.title("Text-to-Math Solver")
st.caption("Describe a math problem in words. The agent solves it step by step with a calculator. "
           "It remembers earlier problems, so you can ask follow-ups.")

# --- session state: lives as long as this browser session ------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []   # chat transcript shown on screen
if "history" not in st.session_state:
    st.session_state.history = []    # previous questions & answers: [{"question", "answer", "value"}]

try:
    llm = load_llm()
except LLMConfigError as exc:
    st.error(str(exc))
    st.stop()

if "solver" not in st.session_state:
    st.session_state.solver = MathSolver(llm)  # holds the agent's memory for THIS session
solver: MathSolver = st.session_state.solver

# --- sidebar: session info, history, examples ------------------------------------------------
with st.sidebar:
    st.header("Session")
    st.write(f"**Model:** `{config.GROQ_MODEL}`")
    st.write(f"**Problems solved:** {len(st.session_state.history)}")
    st.write(f"**Previous result (ans):** {solver.last_result if solver.last_result is not None else '-'}")
    if st.button("Clear session", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.session_state.history = []
        st.session_state.solver = MathSolver(llm)
        st.rerun()

    st.header("Previous questions & answers")
    if not st.session_state.history:
        st.caption("Nothing yet.")
    for index, item in enumerate(reversed(st.session_state.history), start=1):
        number = len(st.session_state.history) - index + 1
        with st.expander(f"{number}. {item['question'][:45]}{'...' if len(item['question']) > 45 else ''}"):
            st.write(f"**Q:** {item['question']}")
            st.write(f"**A:** {item['answer']}")

    st.header("Try an example")
    suggestions = FOLLOW_UPS if st.session_state.history else EXAMPLES
    for text in suggestions:
        if st.button(text, key=f"ex_{text}", use_container_width=True):
            st.session_state.pending = text
            st.rerun()

# --- show the conversation so far ---------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            continue
        if message.get("steps_text"):
            st.markdown(message["steps_text"])
        if message.get("answer_line"):
            st.success(f"Answer: {message['answer_line']}")
        elif not message.get("steps_text"):
            st.markdown(message["content"])
        if message.get("trace"):
            with st.expander("Show the agent's reasoning (Thought / Action / Observation)"):
                st.code(message["trace"], language="text")
        if message.get("meta"):
            st.caption(message["meta"])

# --- new question -----------------------------------------------------------------------------
prompt = st.chat_input("Type a math problem, e.g. 'A book costs 450 rupees; what do 4 books cost?'")
if not prompt:
    prompt = st.session_state.pop("pending", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Solving step by step ..."):
                solved = solver.solve(prompt)
        except ValueError as exc:                 # blank / too long
            st.warning(str(exc))
            st.session_state.messages.pop()
        except MathAgentError as exc:             # model / network problem
            st.error(f"{exc}\n\nPlease try again - your earlier problems are still remembered.")
            st.session_state.messages.pop()
        except Exception as exc:                  # never show a stack trace
            st.error(f"Unexpected error ({type(exc).__name__}). Please try again.")
            st.session_state.messages.pop()
        else:
            steps_text, answer_line = split_answer(solved.answer)
            st.session_state.messages.append({
                "role": "assistant",
                "content": solved.answer,
                "steps_text": steps_text if answer_line else "",
                "answer_line": answer_line,
                "trace": format_trace(solved),
                "meta": f"tools: {', '.join(solved.tools_used) or 'none'} | {solved.elapsed_seconds:.1f}s",
            })
            if not solved.stopped_early:
                st.session_state.history.append(
                    {"question": prompt, "answer": answer_line or solved.answer, "value": solved.value}
                )
            st.rerun()  # redraw from state (also refreshes the sidebar)
