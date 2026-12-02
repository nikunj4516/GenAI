"""
PART 1 - Task 1: Understanding Chat Messages (conceptual)

  1. What are SystemMessage, HumanMessage and AIMessage?
  2. Why is message-based prompting better than single prompts?

The written answers are in task1_chat_messages_answers.md. This file shows the same ideas with real objects.
Parts 1-2 need no LLM. Part 3 uses the LLM when one is available.

Run:  python PART1_Messages_And_Placeholders/task1_chat_messages.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import models


def main():
    print("=" * 70)
    print("TASK 1: UNDERSTANDING CHAT MESSAGES")
    print("=" * 70)

    print("\n[1] The three message types")
    system = SystemMessage(content="You are a friendly Python tutor. Answer in one sentence.")
    human = HumanMessage(content="What is a list?")
    ai = AIMessage(content="A list is an ordered, changeable collection of items written in square brackets.")
    for message, meaning in (
        (system, "sets the rules and the role of the assistant; written by the developer, sent first"),
        (human, "what the user says"),
        (ai, "what the model answered earlier (this is how the model 'remembers' its own replies)"),
    ):
        print(f"    {type(message).__name__:<14} type={message.type:<7} {meaning}")
        print(f"        content: {message.content!r}")

    print("\n    The same conversation as plain dictionaries (what the OpenAI API receives):")
    print("    " + str([{"role": {"human": "user", "ai": "assistant"}.get(m.type, m.type), "content": m.content[:30] + "..."}
                        for m in (system, human, ai)]))

    print("\n[2] Single prompt vs messages: what the model sees for the follow-up 'Give an example'")
    single = "Give an example"
    messages = [system, human, ai, HumanMessage(content="Give an example")]
    print(f"    single prompt : {single!r}  -> 1 string, no idea what 'an example' refers to")
    print(f"    messages      : {len(messages)} messages -> role, earlier question and earlier answer are all there")
    for line in ("{}: {}".format(type(m).__name__, m.content) for m in messages):
        print("        " + line)

    print(f"\n[3] Try it with the LLM ({models.provider_label()})")
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        print("    skipped - no LLM available.\n    " + str(error).replace("\n", "\n    "))
        print("\n    (Parts 1 and 2 above need no LLM. The answers to the two questions are in task1_chat_messages_answers.md)")
        return
    try:
        print(f"    single prompt 'Give an example'  -> {llm.invoke(single).content.strip()[:300]}")
        print(f"    with the 4 messages              -> {llm.invoke(messages).content.strip()[:300]}")
    except Exception as error:
        models.fail_llm(error)
    print("\n    Compare the two answers: only the second one can know what the example should be about.")


if __name__ == "__main__":
    main()
