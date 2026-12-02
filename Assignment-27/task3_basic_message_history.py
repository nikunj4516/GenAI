"""
PART 2 - Task 3: Basic Message History

  1. Store the conversation messages in a list
  2. Append the user message and the AI message after every interaction
  3. Pass the FULL history to the LLM

The whole mechanism is a few lines (see `chat_turn` below):

    history = []
    reply   = chain.invoke({"history": history, "question": question})   # 3. full history goes to the model
    history.append(HumanMessage(question))                               # 2. append the user message
    history.append(AIMessage(reply))                                     #    and the AI message

Nothing is trimmed here, so the history grows with every turn. Task 4 shows how to limit it.

Part A uses a SIMULATED model that records what it receives (no LLM needed), so you can see exactly what is sent.
Part B has a real conversation with the LLM when one is available.

Run:  python PART2_Conversation_History/task3_basic_message_history.py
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
from history import count_tokens, describe
from prompts import TUTOR_PROMPT
from simulated import RecordingModel


def chat_turn(chain, history, question):
    """One interaction: send the full history, then append the user message and the AI message."""
    answer = chain.invoke({"history": history, "question": question}).strip()
    history.append(HumanMessage(content=question))        # append the user message
    history.append(AIMessage(content=answer))             # append the AI message
    return answer


def part_a():
    print("\n" + "=" * 70)
    print("PART A: WHAT IS SENT TO THE MODEL  (SIMULATED model, records its input)")
    print("=" * 70)
    model = RecordingModel()
    chain = TUTOR_PROMPT | model | StrOutputParser()
    history = []
    questions = config.PLACEHOLDER_TURNS + ["Show me one more example.", "Thanks!"]
    print(f"  {'turn':<5}{'past messages sent':<22}{'approx. tokens of past':<24}{'history after the turn'}")
    for i, question in enumerate(questions, start=1):
        sent_before = list(history)
        chat_turn(chain, history, question)
        print(f"  {i:<5}{len(sent_before):<22}{count_tokens(sent_before):<24}{len(history)} messages")
    print("\n  Every turn receives ALL earlier messages: 0, 2, 4, 6, 8. The history grows without limit.")
    last = model.received[-1]
    print(f"\n  The last call of the model received {len(last)} messages (1 system + {len(last) - 2} history + 1 new question):")
    for line in describe(last, 60):
        print("    " + line)


def part_b():
    print("\n" + "=" * 70)
    print(f"PART B: A REAL CONVERSATION WITH FULL HISTORY  ({models.provider_label()})")
    print("=" * 70)
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        print("  skipped - no LLM available.\n  " + str(error).replace("\n", "\n  "))
        return
    chain = TUTOR_PROMPT | llm | StrOutputParser()
    history = []
    questions = ["What is a Python dictionary?", "Give an example", "How do I read the value of one key?", "What happens if the key does not exist?"]
    try:
        for i, question in enumerate(questions, start=1):
            answer = chat_turn(chain, history, question)
            print(f"\n  Turn {i} (history sent: {len(history) - 2} messages)\n  You: {question}\n  Bot: {answer}")
    except Exception as error:
        models.fail_llm(error)
    print(f"\n  Final history: {len(history)} messages ({count_tokens(history)} approximate tokens).")
    print("  The last two questions only make sense because the earlier messages were passed along.")


def main():
    print("=" * 70)
    print("TASK 3: BASIC MESSAGE HISTORY")
    print("=" * 70)
    part_a()
    part_b()


if __name__ == "__main__":
    main()
