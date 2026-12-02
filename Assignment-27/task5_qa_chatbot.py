"""
PART 3 - Task 5: Q&A Chatbot with Message History

A chatbot that
  1. accepts user questions
  2. uses the message history for context          (Chatbot in chatbot.py: system + MessagesPlaceholder + question)
  3. responds based on the previous conversation   (follow-ups are checked automatically)

Test conversation (the three follow-up questions of the assignment):
    "Explain Python lists"  ->  "Give an example"  ->  "What about tuples?"

The chatbot also keeps its history within the limits of config.py (Task 4), and a control run shows what happens WITHOUT
history: the follow-up "Give an example" cannot be answered correctly.

Needs:  an LLM (OpenAI key or Ollama), see .env.example
Run:    python PART3_QA_Chatbot/task5_qa_chatbot.py
        python PART3_QA_Chatbot/task5_qa_chatbot.py --interactive     (chat in the terminal)
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from chatbot import Chatbot, create_tutor_bot
from prompts import TUTOR_PROMPT


def interactive(bot):
    print("\nAsk about Python. Commands: 'reset' forgets the conversation, 'exit' quits.")
    while True:
        try:
            question = input("\nyou> ").strip()
        except EOFError:
            break
        if question.lower() in ("exit", "quit", "q", ""):
            break
        if question.lower() == "reset":
            bot.reset()
            print("(conversation forgotten)")
            continue
        try:
            print("bot> ", end="", flush=True)
            for piece in bot.stream(question):
                print(piece, end="", flush=True)
            print(f"\n     [remembers {len(bot.history)} messages]")
        except Exception as error:
            print(f"\n(request failed: {type(error).__name__}: {str(error)[:150]})")


def main():
    parser = argparse.ArgumentParser(description="Q&A chatbot with message history")
    parser.add_argument("--interactive", action="store_true", help="chat in the terminal")
    args = parser.parse_args()

    print("=" * 70)
    print("TASK 5: Q&A CHATBOT WITH MESSAGE HISTORY")
    print("=" * 70)
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")

    bot = create_tutor_bot(llm)
    print(f"\nLLM: {models.provider_label()}   |   memory limit: {config.MAX_HISTORY_MESSAGES} messages / ~{config.MAX_HISTORY_TOKENS} tokens")

    if args.interactive:
        interactive(bot)
        return

    passed = 0
    try:
        print("\n--- A) Conversation WITH history ---")
        for i, case in enumerate(config.TUTOR_FOLLOW_UPS, start=1):
            turn = bot.ask(case["question"])
            ok = any(w.lower() in turn.answer.lower() for w in case["expected_any"])
            passed += ok
            print(f"\nTurn {i}  You: {case['question']}")
            print(f"        Bot: {turn.answer}")
            print(f"        [history sent: {turn.sent_history} messages | check: {'PASS' if ok else 'FAIL'} "
                  f"(expects one of {case['expected_any']})]")

        print("\n--- B) Control: the same follow-up WITHOUT history (a fresh chatbot) ---")
        fresh = Chatbot(llm, TUTOR_PROMPT)
        lonely = fresh.ask(config.TUTOR_FOLLOW_UPS[1]["question"])
        print(f"You: {config.TUTOR_FOLLOW_UPS[1]['question']}")
        print(f"Bot: {lonely.answer}")
        print("     (with no history the bot cannot know what 'an example' refers to: it asks or guesses)")

        print("\n--- C) The history the bot holds after the conversation ---")
        for message in bot.history.messages:
            kind = "You" if message.type == "human" else "Bot"
            text = " ".join(message.content.split())
            print(f"  {kind}: {text[:90]}{'...' if len(text) > 90 else ''}")
    except Exception as error:
        models.fail_llm(error)

    print("\n" + "=" * 70)
    print(f"SUMMARY: {passed} / {len(config.TUTOR_FOLLOW_UPS)} follow-up checks passed (keyword checks on the answers)")
    print("=" * 70)
    print("Run with --interactive to chat with it yourself.")


if __name__ == "__main__":
    main()
