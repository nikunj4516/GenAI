"""
prompts.py - Task 5: one prompt template per task type, built for a small code model (CodeLlama 7B).

Every template is a ChatPromptTemplate: a SYSTEM message (the role, the rules and the exact answer format) and a HUMAN message
(the user's request or code). Why they look like this:
  * the answer format is a fixed list of markdown headings -> every answer has the same structure and is easy to read and to check
  * one heading per question the reader has (what is wrong? what is the fixed code? what changed?)
  * all code must be in ```python blocks -> the app can show it, copy it and check its syntax
  * short, direct rules with an example of the first heading; small models follow short rules better than long ones
"""

from langchain_core.prompts import ChatPromptTemplate

TASKS = ["Generate Code", "Explain Code", "Debug Code", "Optimize Code"]

# For every task: the instruction, and the sections every answer must contain, in this order: (heading, what goes into it).
SECTIONS = {
    "Generate Code": ("Write Python code for the user's request.", [
        ("## Code", "one complete function (type hints and a docstring) in a code block"),
        ("## How it works", "2 to 4 short bullet points"),
        ("## Example usage", "a short code block with 2 or 3 calls; show the expected output as comments"),
    ]),
    "Explain Code": ("Explain the user's Python code to a developer who has not seen it.", [
        ("## Summary", "one or two sentences: what the code does"),
        ("## Step by step", "a numbered list, one item per important line or block"),
        ("## Things to watch out for", "1 to 3 bullet points: edge cases, assumptions, possible errors (write None if there are none)"),
    ]),
    "Debug Code": ("Find and fix the bug in the user's Python code. Use the error message when one is given.", [
        ("## Problem", "one or two sentences: what is wrong and why it fails"),
        ("## Fixed code", "the complete corrected code in a code block"),
        ("## What was changed", "a bullet list of the exact changes"),
    ]),
    "Optimize Code": ("Improve the user's Python code for speed, readability and good practice WITHOUT changing what it does.", [
        ("## Issues found", "a bullet list of the problems (slow parts, unclear code, bad practice)"),
        ("## Improved code", "the complete improved code in a code block"),
        ("## Why it is better", "a bullet list; mention the time complexity when it changed"),
    ]),
}

# The headings every answer must contain, in this order.
HEADINGS = {task: [heading for heading, _ in sections] for task, (_, sections) in SECTIONS.items()}

# Which heading holds the main code block (None = no code block is required).
CODE_HEADING = {
    "Generate Code": "## Code",
    "Explain Code": None,
    "Debug Code": "## Fixed code",
    "Optimize Code": "## Improved code",
}

ROLE = ("You are an expert Python coding assistant. You write correct, readable, PEP 8 Python and explain it in plain, short sentences "
        "for a developer.")

RULES = (
    "Rules:\n"
    "- Answer ONLY in the format below. Write each heading exactly as quoted (for example ## Code), in this order. Write nothing before the first heading.\n"
    "- Put every piece of code in a ```python code block.\n"
    "- Keep each section short and concrete. No greetings, no apologies.\n"
    "- If the request is not about Python code, say so in the first section and stop."
)

HUMAN = {
    "Generate Code": "Request: {request}",
    "Explain Code": "Explain this code:\n```python\n{code}\n```",
    "Debug Code": "Fix this code:\n```python\n{code}\n```\nError message:\n{error}",
    "Optimize Code": "Optimize this code:\n```python\n{code}\n```",
}

INPUT_VARIABLES = {
    "Generate Code": ["request"],
    "Explain Code": ["code"],
    "Debug Code": ["code", "error"],
    "Optimize Code": ["code"],
}

RETRY_MESSAGE = ("Your answer did not follow the format. Answer again, using exactly these headings in this order: {headings}. "
                 "Put all code in ```python blocks. Problem with your last answer: {problems}.")


def build_prompt(task):
    """The ChatPromptTemplate (system + human) for one task type."""
    if task not in TASKS:
        raise ValueError(f"Unknown task type '{task}'. Choose one of: {', '.join(TASKS)}.")
    intro, sections = SECTIONS[task]
    lines = [f'{number}. "{heading}": {what}' for number, (heading, what) in enumerate(sections, start=1)]
    system = f"{ROLE}\n\n{RULES}\n\nTask: {intro}\nYour answer has exactly these {len(sections)} sections, each starting with its heading line:\n" + "\n".join(lines)
    return ChatPromptTemplate.from_messages([("system", system.replace("{", "{{").replace("}", "}}")), ("human", HUMAN[task])])
