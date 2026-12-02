"""
PART 1 - Task 3 (optional): Multi-Turn Q&A

  1. Maintain a simple conversation history
  2. Ask follow-up questions
  3. Observe how OpenAI handles context

Part A  WITHOUT history: every question is sent alone, so "there" and "the two cities" cannot be understood
Part B  WITH history: the earlier questions and answers are sent with each new question (MessagesPlaceholder)

Run:  python PART1_OpenAI_QA_Chatbot/task3_multi_turn_openai.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from qa import CHAT_PROMPT, Conversation, build_chain


def main():
    print("=" * 70)
    print("TASK 3: MULTI-TURN Q&A WITH OPENAI")
    print("=" * 70)
    try:
        models.check_model("openai")
    except models.ModelNotConfigured as error:
        models.fail(str(error))
    print(f"\nModel: {models.label('openai')}")
    questions = config.FOLLOW_UP_CONVERSATION

    try:
        print("\n--- Part A: NO history (each question alone) ---")
        chain = build_chain("openai", CHAT_PROMPT)
        for question in questions:
            print(f"You: {question}\nBot: {chain.invoke({'question': question, 'chat_history': []}).strip()}\n")

        print("--- Part B: WITH history (the chat so far is sent every time) ---")
        chat = Conversation("openai")
        for question in questions:
            sent = len(chat.history)
            answer = chat.ask(question)
            print(f"You: {question}\nBot: {answer}\n     (sent {sent} earlier messages, memory now {len(chat.history)})\n")
    except Exception as error:
        models.fail(models.explain_error(error))

    print("OBSERVATION: the model itself remembers nothing between calls. 'How many people live there?' and")
    print("'Which of the two cities is bigger?' should only be answerable in Part B, because the history is sent along with the question.")
    print("Compare the two parts above: without history a model has to ask what you mean or guess.")


if __name__ == "__main__":
    main()
