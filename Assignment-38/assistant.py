"""
assistant.py - the coding assistant itself (Task 3). Used by the task files and by the Streamlit app.

    generate_code(request)        explain_code(code)        fix_bug(code, error="")        optimize_code(code)
    run_task(task, text, error="")   the same, chosen by the task name used in the app's dropdown

Every function returns a Result with the model's answer, the main code block, a list of problems found in the answer
(missing headings, no code block, cut-off answer, code that does not parse) and how long it took.
The assistant asks again ONCE when the answer does not follow the format (config.FORMAT_RETRIES);
a cut-off answer is only flagged, because asking again would hit the same token limit.
Generated code is never executed - it is only parsed (ast.parse) to check the syntax.
"""

import ast
import os
import re
import sys
import time
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings
import models
import prompts

NO_ERROR_GIVEN = "(no error message given - find the bug by reading the code)"
_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class Result:
    task: str
    answer: str                       # the model's full answer (markdown)
    code: str = ""                    # the main code block of the answer ("" when there is none)
    problems: list = field(default_factory=list)      # what is wrong with the answer (empty = looks fine)
    syntax_ok: object = None          # True / False for the main code block, None when there is no code
    syntax_error: str = ""
    seconds: float = 0.0
    attempts: int = 1                 # 2 when the first answer ignored the format
    model: str = ""
    prompt: str = ""                  # the exact text sent to the model (for the "Prompt" tab)


# ------------------------------------------------------------------ cleaning the input
def strip_fences(text):
    """Remove a ```python ... ``` wrapper when the user pasted one (the templates add their own)."""
    text = text.strip("\n")
    match = re.fullmatch(r"\s*```[ \t]*(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```\s*", text, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else text


def check_input(task, text):
    """Raise ValueError with a helpful message when the input cannot be used."""
    if task not in prompts.TASKS:
        raise ValueError(f"Unknown task type '{task}'. Choose one of: {', '.join(prompts.TASKS)}.")
    if not text or not text.strip():
        what = "describe the code you want" if task == "Generate Code" else "paste the Python code"
        raise ValueError(f"Please {what} first - the input is empty.")
    if len(text) > config.MAX_INPUT_CHARS:
        raise ValueError(f"The input has {len(text):,} characters; the limit is {config.MAX_INPUT_CHARS:,} "
                         "(a small local model loses track of very long inputs). Send a shorter part of the code.")


# ------------------------------------------------------------------ reading the answer
def code_blocks(answer):
    """All ```python blocks of the answer (text only)."""
    return [block.rstrip() for block in _FENCE.findall(answer)]


def section(answer, heading):
    """The text under `heading` up to the next '## ' heading ('' when the heading is missing)."""
    match = re.search(rf"^{re.escape(heading)}[ \t]*:?[ \t]*$", answer, re.MULTILINE | re.IGNORECASE)
    if not match:
        return ""
    rest = answer[match.end():]
    following = re.search(r"^## ", rest, re.MULTILINE)
    return rest[: following.start()] if following else rest


def main_code(answer, task):
    """The code block under the task's code heading; the first block when the heading is missing."""
    heading = prompts.CODE_HEADING[task]
    if heading is None:
        return ""
    in_section = code_blocks(section(answer, heading))
    if in_section:
        return in_section[0]
    blocks = code_blocks(answer)
    return blocks[0] if blocks else ""


def find_problems(answer, task):
    """What is wrong with the answer (a list of short messages; empty = it follows the format)."""
    problems = []
    if not answer.strip():
        return ["the model returned an empty answer"]
    missing = [h for h in prompts.HEADINGS[task] if not section(answer, h).strip()]
    if missing:
        problems.append("missing section(s): " + ", ".join(missing))
    if prompts.CODE_HEADING[task] and not code_blocks(answer):
        problems.append("no ```python code block")
    if answer.count("```") % 2 == 1:
        problems.append("the answer looks cut off (a code block is not closed) - raise OLLAMA_MAX_TOKENS")
    return problems


def check_syntax(code):
    """(True, '') when the code parses, (False, 'line N: message') when it does not. The code is NOT run."""
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as error:
        return False, f"line {error.lineno}: {error.msg}"


# ------------------------------------------------------------------ running a task
def _variables(task, text, error):
    text = strip_fences(text)
    if task == "Generate Code":
        return {"request": text.strip()}
    if task == "Debug Code":
        return {"code": text, "error": (error or "").strip() or NO_ERROR_GIVEN}
    return {"code": text}


def run_task(task, text, error="", llm=None, temperature=None, retries=None):
    """Run one task type on `text` (a request for Generate Code, otherwise Python code). Returns a Result.

    Raises ValueError for bad input and models.ModelNotConfigured when Ollama / the model is not ready."""
    from langchain_core.messages import AIMessage, HumanMessage

    check_input(task, text)
    retries = config.FORMAT_RETRIES if retries is None else retries
    llm = llm or models.get_chat_model(temperature)
    prompt = prompts.build_prompt(task)
    values = _variables(task, text, error)
    messages = prompt.format_messages(**values)

    started = time.time()
    answer = models.answer_text(llm.invoke(messages))
    problems, attempts = find_problems(answer, task), 1
    while problems and not any("cut off" in p for p in problems) and attempts <= retries:    # asking again would hit the same limit
        reminder = prompts.RETRY_MESSAGE.format(headings=", ".join(prompts.HEADINGS[task]), problems="; ".join(problems))
        retry_answer = models.answer_text(llm.invoke(messages + [AIMessage(content=answer), HumanMessage(content=reminder)]))
        retry_problems = find_problems(retry_answer, task)
        attempts += 1
        if len(retry_problems) <= len(problems):          # keep the better of the two answers
            answer, problems = retry_answer, retry_problems

    code = main_code(answer, task)
    result = Result(task=task, answer=answer.strip(), code=code, problems=problems, attempts=attempts,
                    seconds=time.time() - started, model=config.OLLAMA_MODEL,
                    prompt="\n\n".join(f"[{m.type}]\n{m.content}" for m in messages))
    if code:
        result.syntax_ok, result.syntax_error = check_syntax(code)
        if result.syntax_ok is False:
            result.problems.append(f"the code has a syntax error ({result.syntax_error})")
    return result


# ------------------------------------------------------------------ Task 3: the four features
def generate_code(request, **options):
    """1. Code generation: a Python function for the request."""
    return run_task("Generate Code", request, **options)


def explain_code(code, **options):
    """2. Code explanation."""
    return run_task("Explain Code", code, **options)


def fix_bug(code, error="", **options):
    """3. Bug fixing: the corrected code; `error` is the error message / traceback (optional but helps a lot)."""
    return run_task("Debug Code", code, error=error, **options)


def optimize_code(code, **options):
    """4. Optimization suggestions: improved code and the reasons."""
    return run_task("Optimize Code", code, **options)
