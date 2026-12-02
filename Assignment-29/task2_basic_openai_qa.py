"""
PART 1 - Task 2: Basic OpenAI Q&A Chatbot

  1. ChatPromptTemplate with a system message (role of the assistant) and a human message (the question)
  2. Pass the user questions to the OpenAI model
  3. Print the responses
  4. Test with at least 5 different questions   (config.QUESTIONS has 5)

Run:  python PART1_OpenAI_QA_Chatbot/task2_basic_openai_qa.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from qa import BASIC_PROMPT, build_chain


def main():
    print("=" * 70)
    print("TASK 2: BASIC OPENAI Q&A CHATBOT")
    print("=" * 70)
    try:
        chain = build_chain("openai", BASIC_PROMPT)
    except models.ModelNotConfigured as error:
        models.fail(str(error))

    print(f"\nModel: {models.label('openai')}")
    print("\nPrompt template:")
    for message in BASIC_PROMPT.messages:
        print(f"  [{message.__class__.__name__.replace('MessagePromptTemplate', '')}] {message.prompt.template}")

    answered = 0
    for number, question in enumerate(config.QUESTIONS, start=1):
        print(f"\nQ{number}: {question}")
        try:
            answer = chain.invoke({"question": question}).strip()
        except Exception as error:
            models.fail(models.explain_error(error))
        print(f"A{number}: {answer}")
        answered += bool(answer)

    print(f"\nTASK 2 COMPLETE: {answered}/{len(config.QUESTIONS)} questions answered (each question is independent, no memory).")


if __name__ == "__main__":
    main()
