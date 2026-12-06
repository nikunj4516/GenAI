"""
chains.py - the prompts and chains shared by Parts 2 and 3.

    question_chain(llm)       prompt | llm | parser          for plain questions (Tasks 5, 6)
    normal_movie_prompt()     PromptTemplate  (ONE text)      \\ same words,
    chat_movie_prompt()       ChatPromptTemplate (system+human) / different structure  (Tasks 7-10)
    run_inputs(chain, items)  runs a chain over many inputs and measures it
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
import hf_models
import quality

QUESTION_TEMPLATE = "Answer the question briefly.\n\n{question}"


def question_chain(llm):
    """The same chain for ANY model: only `llm` changes (this is what 'replace OpenAI with HuggingFace' means)."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate

    prompt = PromptTemplate.from_template(QUESTION_TEMPLATE)
    return prompt | llm | StrOutputParser()


def normal_movie_prompt():
    """A normal PromptTemplate: the role, the job and the movie are ONE piece of text."""
    from langchain_core.prompts import PromptTemplate

    return PromptTemplate.from_template(
        config.SYSTEM_MESSAGE + "\n\n{task}\n\nMovie: {title}\nDescription: {overview}"
    )


def chat_movie_prompt():
    """A ChatPromptTemplate: the role is a SYSTEM message, the job and the movie are a HUMAN message."""
    from langchain_core.prompts import ChatPromptTemplate

    return ChatPromptTemplate.from_messages([
        ("system", config.SYSTEM_MESSAGE),
        ("human", "{task}\n\nMovie: {title}\nDescription: {overview}"),
    ])


def run_inputs(chain, items, prompt_text_of=None):
    """Run `chain` once for every (input, expected) item.

    Returns a list of dicts {answer, seconds, flags, error}. A failing call is recorded, not raised,
    so one bad answer does not stop the comparison."""
    results = []
    for inputs, expected in items:
        shown = prompt_text_of(inputs) if prompt_text_of else str(inputs)
        try:
            answer, seconds = hf_models.timed(chain.invoke, inputs)
            answer = hf_models.answer_text(answer)
            results.append({"answer": answer, "seconds": seconds, "flags": quality.flags(answer, shown, expected), "error": None})
        except Exception as error:      # noqa: BLE001 - reported to the user
            results.append({"answer": "", "seconds": 0.0, "flags": "ERROR", "error": hf_models.explain_error(error)})
    return results
