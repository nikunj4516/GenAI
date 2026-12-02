"""
PART 4 - Task 6 (Mini Project): Stateful Chatbot Application

A customer support chatbot for CineStream, a (fictional) movie streaming service. It
  * maintains the conversation history          (remembers name, order number, earlier questions)
  * trims old messages                          (limits in config.py: MAX_HISTORY_MESSAGES / MAX_HISTORY_TOKENS)
  * answers questions contextually              ("What is its rating?" after "Tell me about Avatar")
  * uses the movie catalog data/Movie_recommendation.csv for movie facts
  * (optional) has a Streamlit chat UI: task6_streamlit_app.py

Modules used: models.py (LLM) | prompts.py (system + MessagesPlaceholder) | history.py (trimming) |
              chatbot.py (the memory loop) | catalog.py (CSV lookup) | support_bot.py (everything together)

Modes:
    python PART4_Mini_Project/task6_stateful_chatbot.py                  scripted support conversation
    python PART4_Mini_Project/task6_stateful_chatbot.py --interactive    chat in the terminal
    python PART4_Mini_Project/task6_stateful_chatbot.py --small-memory   same demo with a 4-message memory (shows forgetting)

Needs:  an LLM (OpenAI key or Ollama), see .env.example
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from support_bot import SupportBot


def interactive(bot):
    print("\nYou are talking to CineStream support. Commands: /history  /reset  /exit")
    while True:
        try:
            question = input("\nyou> ").strip()
        except EOFError:
            break
        if question.lower() in ("/exit", "exit", "quit", ""):
            break
        if question.lower() == "/reset":
            bot.reset()
            print("(conversation forgotten)")
            continue
        if question.lower() == "/history":
            print(f"(model memory: {len(bot.history)} messages | full transcript: {len(bot.log)} messages | "
                  f"movies in focus: {[m['title'] for m in bot.active_movies] or 'none'})")
            for message in bot.history.messages:
                print(f"   {'You' if message.type == 'human' else 'Bot'}: {' '.join(message.content.split())[:100]}")
            continue
        try:
            print("bot> ", end="", flush=True)
            for piece in bot.stream(question):
                print(piece, end="", flush=True)
            print(f"\n     [memory: {len(bot.history)} messages]")
        except Exception as error:
            print(f"\n(request failed: {type(error).__name__}: {str(error)[:150]})")


def main():
    parser = argparse.ArgumentParser(description="Stateful customer support chatbot")
    parser.add_argument("--interactive", action="store_true", help="chat in the terminal")
    parser.add_argument("--small-memory", action="store_true", help="remember only 4 messages (shows forgetting)")
    args = parser.parse_args()

    print("=" * 70)
    print("TASK 6: STATEFUL CHATBOT (CineStream customer support)")
    print("=" * 70)
    try:
        llm = models.get_llm()
        max_messages = 4 if args.small_memory else config.MAX_HISTORY_MESSAGES
        bot = SupportBot(llm, max_messages=max_messages)
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM available.\n{error}")
    except Exception as error:
        models.fail_llm(error)

    print(f"\nLLM: {models.provider_label()}   |   catalog: {len(bot.catalog.rows)} movies   |   "
          f"memory limit: {max_messages} messages / ~{config.MAX_HISTORY_TOKENS} tokens")

    if args.interactive:
        interactive(bot)
        return

    try:
        for i, question in enumerate(config.SUPPORT_DEMO, start=1):
            turn = bot.ask(question)
            focus = ", ".join(m["title"] for m in bot.active_movies) or "-"
            print(f"\nTurn {i}  Customer: {question}")
            print(f"        Support : {turn.answer}")
            print(f"        [history sent: {turn.sent_history} msgs | dropped: {turn.dropped} | memory now: {turn.history_size} msgs | movie in focus: {focus}]")
    except Exception as error:
        models.fail_llm(error)

    print("\n" + "=" * 70)
    print(f"Memory at the end: {len(bot.history)} messages (limit {max_messages}); full transcript: {len(bot.log)} messages.")
    if len(bot.log) > max_messages:
        print("The conversation is longer than the limit, so the oldest messages were trimmed: the order number from turn 1 is no")
        print("longer in the model's memory. Read the answer to the last question to see how the bot handled it.")
    else:
        print("Everything still fits into the memory, so the bot can recall the name and order number from turn 1.")
        print("Run with --small-memory to see what happens when old messages are trimmed away.")
    print("=" * 70)


if __name__ == "__main__":
    main()
