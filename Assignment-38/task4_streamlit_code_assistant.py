"""
Task 4 - Streamlit coding assistant (CodeLlama through Ollama).

  * a text area for the code or the prompt (and, for Debug Code, an optional error message)
  * a dropdown for the task type: Generate Code, Explain Code, Debug Code, Optimize Code
  * the answer is shown as formatted markdown, the main code block separately (with a copy button and a download button),
    plus checks of the answer, and a tab with the exact prompt that was sent

Run:  streamlit run PART2_CodeLlama_Application/task4_streamlit_code_assistant.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import streamlit as st

import assistant
import models
import prompts
import samples

st.set_page_config(page_title="CodeLlama Coding Assistant", page_icon="🧑‍💻", layout="wide")

LABELS = {
    "Generate Code": ("Describe the code you want", "For example: Write a Python function to check prime numbers"),
    "Explain Code": ("Paste the Python code to explain", "Paste your code here"),
    "Debug Code": ("Paste the Python code that fails", "Paste your code here"),
    "Optimize Code": ("Paste the Python code to optimize", "Paste your code here"),
}


def load_example():
    """Callback of the 'Load example' button: fills the text areas with a ready-made example for the chosen task."""
    sample = samples.SAMPLES[st.session_state.task]
    st.session_state.text = sample["text"]
    st.session_state.error = sample["error"]


if "history" not in st.session_state:
    st.session_state.history = []             # [Result], newest last
    st.session_state.result = None
    st.session_state.text = ""
    st.session_state.error = ""

st.title("🧑‍💻 CodeLlama Coding Assistant")
st.caption("Runs locally with Ollama - your code never leaves your computer.")

with st.sidebar:
    st.header("Model")
    st.write(f"**{config.OLLAMA_MODEL}** via Ollama")
    ok, reason = models.is_available()
    if ok:
        st.success("Ollama is running and the model is ready.")
    else:
        st.error(reason)
    temperature = st.slider("Temperature", 0.0, 1.0, float(config.OLLAMA_TEMPERATURE), 0.05,
                            help="Low = more predictable code. High = more varied (and more mistakes).")
    st.caption(f"Context window: {config.OLLAMA_NUM_CTX} tokens - longest answer: {config.OLLAMA_MAX_TOKENS} tokens - "
               f"input limit: {config.MAX_INPUT_CHARS:,} characters")
    if st.session_state.history and st.button("Clear history"):
        st.session_state.history, st.session_state.result = [], None
        st.rerun()

left, right = st.columns([1, 1.3], gap="large")

with left:
    task = st.selectbox("Task type", prompts.TASKS, key="task")
    label, placeholder = LABELS[task]
    st.text_area(label, key="text", height=300, placeholder=placeholder)
    if task == "Debug Code":
        st.text_area("Error message / traceback (optional, but it helps a lot)", key="error", height=110)
    buttons = st.columns([1, 1])
    run = buttons[0].button("Run", type="primary", use_container_width=True)
    buttons[1].button("Load example", on_click=load_example, use_container_width=True)

if run:
    try:
        assistant.check_input(task, st.session_state.text)
        with left, st.spinner(f"{config.OLLAMA_MODEL} is working (a 7B model can take a minute on a CPU)..."):
            st.session_state.result = assistant.run_task(task, st.session_state.text, st.session_state.get("error", "") if task == "Debug Code" else "",
                                                         temperature=temperature)
        st.session_state.history.append(st.session_state.result)
    except ValueError as error:                         # empty / too long input
        st.session_state.result = None
        left.warning(str(error))
    except models.ModelNotConfigured as error:          # Ollama not running / model not pulled
        st.session_state.result = None
        left.error(str(error))
    except Exception as error:                          # noqa: BLE001 - shown to the user
        st.session_state.result = None
        left.error(models.explain_error(error))

with right:
    result = st.session_state.result
    if result is None:
        st.info("Choose a task type, enter your code or prompt and press **Run**. The result appears here. "
                "Press **Load example** to try a ready-made input.")
    else:
        syntax = {None: "no code block", True: "code parses", False: "syntax error"}[result.syntax_ok]
        st.caption(f"{result.task} · {result.model} · {result.seconds:.1f}s · {result.attempts} attempt(s) · {syntax}")
        for problem in result.problems:
            st.warning(f"Check the answer: {problem}")
        answer_tab, code_tab, prompt_tab = st.tabs(["Answer", "Code only", "Prompt sent"])
        with answer_tab:
            st.markdown(result.answer)
        with code_tab:
            if result.code:
                st.code(result.code, language="python")
                st.download_button("Download as .py", result.code, file_name="assistant_code.py", mime="text/x-python")
                st.caption("The code was only parsed, never run. Test it yourself before you use it.")
            else:
                st.write("This answer has no main code block (normal for Explain Code).")
        with prompt_tab:
            st.text(result.prompt)

if len(st.session_state.history) > 1:
    with st.expander(f"Earlier results in this session ({len(st.session_state.history) - 1})"):
        for old in reversed(st.session_state.history[:-1]):
            st.markdown(f"**{old.task}** · {old.seconds:.1f}s")
            st.markdown(old.answer)
            st.divider()
