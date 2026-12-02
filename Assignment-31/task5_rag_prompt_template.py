"""
PART 3 - Task 5: RAG Prompt Template

A ChatPromptTemplate with
  1. a system message with the RAG instructions   (answer only from the context, say "I don't know" otherwise)
  2. a MessagesPlaceholder for the chat history
  3. a human message with the current question

The template is in prompts.py (RAG_PROMPT). Parts 1-3 build and check the prompt without an LLM.
Part 4 sends it to the LLM (an answer that is in the context, one that is not).

Run:  python PART3_Conversational_Prompt/task5_rag_prompt_template.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

import models
from prompts import RAG_PROMPT, RAG_SYSTEM

CONTEXT = ("[source: action_movies.pdf p.2: Avatar]\nTitle: Avatar\nReleased: 2009-12-10 | Runtime: 162 minutes | Rating: 7.2 out of 10\n"
           "Story: In the 22nd century, a paraplegic Marine is dispatched to the moon Pandora on a unique mission.")


def main():
    print("=" * 70)
    print("TASK 5: RAG PROMPT TEMPLATE")
    print("=" * 70)

    print("\n[1] The three parts of the template")
    for part in RAG_PROMPT.messages:
        print(f"    {type(part).__name__:<32}", end="")
        if hasattr(part, "variable_name"):
            print(f"variable_name = '{part.variable_name}'  (the chat history is injected here)")
        else:
            print(f"input variables = {sorted(part.input_variables)}")
    print(f"    All variables to fill: {sorted(RAG_PROMPT.input_variables)}   (chat_history is optional)")

    print("\n[2] The system message (RAG instructions)")
    print("    " + RAG_SYSTEM.replace("\n", "\n    "))

    print("\n[3] Does the prompt contain the required instructions?")
    checks = {
        "answers only from the retrieved PDF context": "ONLY from the PDF context" in RAG_SYSTEM,
        "says what to reply when the answer is missing": config.NOT_FOUND_ANSWER in RAG_SYSTEM,
        "history only helps to understand follow-ups": "chat history only to understand" in RAG_SYSTEM,
        "has a {context} slot": "{context}" in RAG_SYSTEM,
        "has a MessagesPlaceholder for the history": any(hasattr(m, "variable_name") for m in RAG_PROMPT.messages),
        "ends with the human question": RAG_PROMPT.messages[-1].prompt.template == "{question}",
    }
    for name, ok in checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")

    print("\n[4] Filled prompt with a context and 1 earlier turn (what the LLM receives)")
    history = [HumanMessage(content="Which movie is about a paraplegic Marine?"), AIMessage(content="That is Avatar.")]
    messages = RAG_PROMPT.invoke({"context": CONTEXT, "chat_history": history, "question": "What is its runtime?"}).to_messages()
    for m in messages:
        print(f"    {type(m).__name__:<13} {' '.join(m.content.split())[:92]}{'...' if len(' '.join(m.content.split())) > 92 else ''}")
    print(f"    -> {len(messages)} messages: system (with the context), 2 history messages, the new question")

    print(f"\n[5] Send it to the LLM ({models.provider_label()})")
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        print("    skipped - no LLM available.\n    " + str(error).replace("\n", "\n    "))
        print("\n    (Parts 1-4 above need no LLM and worked.)")
        return
    chain = RAG_PROMPT | llm | StrOutputParser()
    try:
        in_context = chain.invoke({"context": CONTEXT, "chat_history": history, "question": "What is its runtime?"}).strip()
        outside = chain.invoke({"context": CONTEXT, "chat_history": history, "question": "Who directed it?"}).strip()
    except Exception as error:
        models.fail_llm(error)
    print(f"    Q (answer is in the context)    : What is its runtime?\n    A: {in_context}")
    print(f"    Q (answer is NOT in the context): Who directed it?\n    A: {outside}")
    print(f"\n    Grounding check: first answer has '162': {'162' in in_context} | second says it does not know: "
          f"{'i don' in outside.lower().replace(chr(8217), chr(39))}")


if __name__ == "__main__":
    main()
