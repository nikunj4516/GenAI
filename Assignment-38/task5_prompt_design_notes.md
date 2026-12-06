# Task 5 – Prompt design notes

The templates are in `prompts.py`; `task5_prompt_engineering.py` prints them and measures their effect on the output of **your**
CodeLlama. The notes below explain the design choices – check them against what you see.

| Requirement | What the prompts do |
|---|---|
| **Clear** | A system message gives the role ("expert Python coding assistant") and short rules: no greetings, no apologies, short sections, say so if the request is not Python. The human message holds only the user's input, so the rules cannot be confused with the code. |
| **Structured** | Every task type has a fixed list of markdown headings (for example *Problem / Fixed code / What was changed* for debugging). The same headings every time make answers comparable and let the app check them. |
| **Readable** | All code must be in ```` ```python ```` blocks, explanations are short bullet lists or numbered steps, and each section says how long it should be. The app renders the markdown, shows the main code block separately with a copy button, and parses it to check the syntax. |

## Why these choices suit a small model
* CodeLlama 7B follows **short, concrete rules** better than long ones, so each template has 4 rules and a numbered section list.
* The heading names are written in quotes in the prompt and checked in the answer. If a heading is missing, the assistant asks **once more**
  with a reminder (see `assistant.run_task`), and keeps the better of the two answers.
* `temperature` is low (0.2): code needs predictable output more than variety.
* The Debug template passes the **error message** next to the code; when none is given it says so instead of leaving a blank.
* Input is limited (`MAX_INPUT_CHARS`) because the context window is small (`OLLAMA_NUM_CTX`) and the answer has to fit in it too.

## What the checks do not cover
They verify the format, a closed code block and valid syntax. They cannot tell whether a fix is correct, so run the code.
