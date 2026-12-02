"""
PART 1 - Task 1: OpenAI Setup

  1. Configure the OpenAI API key using environment variables
  2. Initialize an OpenAI chat model using LangChain

The key is read from the OPENAI_API_KEY environment variable (or the local .env file, which Git ignores).
It is never printed, only a masked preview.

Run:  python PART1_OpenAI_QA_Chatbot/task1_openai_setup.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models


def main():
    print("=" * 70)
    print("TASK 1: OPENAI SETUP")
    print("=" * 70)

    print("\n1) API key from the environment variable OPENAI_API_KEY")
    key = os.getenv("OPENAI_API_KEY", "")
    if not key or key == "your-openai-api-key-here":
        models.fail("OPENAI_API_KEY is not set.\n  -> Copy '.env.example' to '.env' and paste your key after OPENAI_API_KEY=")
    print(f"   key found: {key[:3]}...{key[-4:]}  ({len(key)} characters, never printed in full)")

    print("\n2) Initialize the chat model with LangChain (ChatOpenAI)")
    llm = models.get_chat_model("openai")
    print(f"   created: {type(llm).__name__}(model='{config.OPENAI_CHAT_MODEL}')")

    print("\n3) A first test message")
    try:
        reply = llm.invoke("Reply with the single word: ready")
    except Exception as error:
        models.fail(models.explain_error(error))
    print(f"   model says: {reply.content.strip()}")
    print("\nTASK 1 COMPLETE: the key is configured and the OpenAI model answers.")


if __name__ == "__main__":
    main()
