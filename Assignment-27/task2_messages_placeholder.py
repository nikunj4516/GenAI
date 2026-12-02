"""
PART 1 - Task 2: MessagesPlaceholder Usage

  1. Create a ChatPromptTemplate
  2. Use MessagesPlaceholder for the chat history
  3. Inject dynamic conversation history into the prompt
  4. Test with 2-3 message turns

    ChatPromptTemplate( system message | MessagesPlaceholder("history") | human message {question} )

The placeholder is NOT filled when the template is created; it is filled every time the prompt is invoked,
with whatever list of messages the conversation has at that moment.

Parts 1-3 need no LLM (they only build prompts). Part 4 runs a real 3-turn conversation with the LLM.

Run:  python PART1_Messages_And_Placeholders/task2_messages_placeholder.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import models

# ---- 1) + 2) the prompt with a placeholder for the history
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", config.TUTOR_SYSTEM),
        MessagesPlaceholder("history"),             # <- the earlier conversation goes here
        ("human", "{question}"),
    ]
)


def show(messages):
    for m in messages:
        print(f"      {type(m).__name__:<13} {' '.join(m.content.split())[:78]}")


def main():
    print("=" * 70)
    print("TASK 2: MessagesPlaceholder")
    print("=" * 70)

    print("\n[1] The template")
    print(f"    Type: {type(prompt).__name__}")
    print(f"    Parts: {[type(m).__name__ for m in prompt.messages]}")
    print(f"    Variables to fill: {sorted(prompt.input_variables)}")

    print("\n[2] Inject history: the placeholder is replaced by the list of messages")
    history = []
    print("    a) first question, history is empty -> the placeholder disappears")
    show(prompt.invoke({"history": history, "question": config.PLACEHOLDER_TURNS[0]}).to_messages())

    history = [HumanMessage(content=config.PLACEHOLDER_TURNS[0]),
               AIMessage(content="A list is an ordered, changeable collection written in square brackets, like [1, 2, 3].")]
    print("    b) second question, history has 1 question/answer pair -> 4 messages")
    show(prompt.invoke({"history": history, "question": config.PLACEHOLDER_TURNS[1]}).to_messages())

    history += [HumanMessage(content=config.PLACEHOLDER_TURNS[1]),
                AIMessage(content="Use the append method: my_list.append(item).")]
    print("    c) third question, history has 2 pairs -> 6 messages (the new question is always last)")
    messages = prompt.invoke({"history": history, "question": config.PLACEHOLDER_TURNS[2]}).to_messages()
    show(messages)
    print(f"\n    The same template produced prompts of different length: it is filled at call time, not at creation time.")

    print("\n[3] What if the history is missing? The placeholder is required here:")
    try:
        prompt.invoke({"question": "Hi"})
    except KeyError as error:
        print(f"    KeyError: {str(error).strip(chr(34)).split('.  ')[0]}  -> use MessagesPlaceholder('history', optional=True) to allow it (prompts.py does)")

    # ---- 4) three turns with the LLM
    print(f"\n[4] Three turns with the LLM ({models.provider_label()}); every turn gets the earlier turns through the placeholder")
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        print("    skipped - no LLM available.\n    " + str(error).replace("\n", "\n    "))
        print("\n    (Parts 1-3 above do not need an LLM and worked. Task 3 shows a full conversation with a simulated model.)")
        return
    chain = prompt | llm
    history = []
    try:
        for i, question in enumerate(config.PLACEHOLDER_TURNS, start=1):
            reply = chain.invoke({"history": history, "question": question})
            print(f"\n    Turn {i}: {question}\n    AI    : {reply.content.strip()}")
            history += [HumanMessage(content=question), AIMessage(content=reply.content)]
    except Exception as error:
        models.fail_llm(error)
    print(f"\n    History after 3 turns: {len(history)} messages. Turns 2 and 3 ('it', 'the last item') were only")
    print("    understandable because the placeholder carried the earlier messages.")


if __name__ == "__main__":
    main()
