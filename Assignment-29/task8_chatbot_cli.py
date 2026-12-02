"""
PART 3 - Task 8 (CLI version): Simple Q&A chatbot app

  * takes user questions
  * lets the user choose the model (OpenAI / Ollama)
  * displays the answers clearly

The conversation memory is shared: you can switch the model in the middle of a chat and the new model sees the
earlier messages.

Commands inside the chat:   /openai   /ollama   /model   /reset   /history   /help   /exit

Run:  python PART3_Unified_QA_App/task8_chatbot_cli.py                       (asks which model, then chat)
      python PART3_Unified_QA_App/task8_chatbot_cli.py --model ollama
      python PART3_Unified_QA_App/task8_chatbot_cli.py --question "What is DNS?" --model openai
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from history import describe
from qa import Conversation

HELP = "Commands: /openai  /ollama (switch model)   /model (show model)   /reset (forget)   /history   /help   /exit"


def choose_model():
    print("\nWhich model do you want to use?")
    print(f"  1) OpenAI  ({models.label('openai')})  - cloud, needs OPENAI_API_KEY")
    print(f"  2) Ollama  ({models.label('ollama')})  - local, needs Ollama running")
    while True:
        try:
            choice = input("Choose 1 or 2 [1]: ").strip().lower() or "1"
        except EOFError:
            return "openai"
        if choice in ("1", "openai"):
            return "openai"
        if choice in ("2", "ollama"):
            return "ollama"
        print("  please type 1 or 2")


def answer(chat, question, model_type):
    """Ask and print the answer; errors are printed, never crash the chat."""
    try:
        text = chat.ask(question, model_type=model_type)
    except models.ModelNotConfigured as error:
        print("\n  [not available] " + str(error).replace("\n", "\n  "))
        return False
    except Exception as error:
        print("\n  " + models.explain_error(error).replace("\n", "\n  "))
        return False
    print(f"\nBot [{models.label(chat.model_type)} | {chat.last_seconds:.1f}s]:\n  " + text.replace("\n", "\n  "))
    return True


def interactive(model_type):
    chat = Conversation(model_type)
    print("\n" + "=" * 70 + "\nQ&A CHATBOT\n" + "=" * 70)
    print(f"Model: {models.label(chat.model_type)}\n{HELP}")
    while True:
        try:
            question = input(f"\nYou ({chat.model_type}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        if not question:
            continue
        command = question.lower()
        if command in ("/exit", "/quit", "exit", "quit"):
            print("Bye!")
            return
        if command == "/help":
            print(HELP)
        elif command in ("/openai", "/ollama"):
            chat.model_type = command[1:]
            ok, reason = models.is_available(chat.model_type)
            print(f"Switched to {models.label(chat.model_type)}." + ("" if ok else "\n  Warning: " + reason.replace("\n", "\n  ")))
        elif command == "/model":
            print(f"Current model: {models.label(chat.model_type)}")
        elif command == "/reset":
            chat.reset()
            print("Conversation memory cleared.")
        elif command == "/history":
            for line in describe(chat.history.messages, 80) or ["(empty)"]:
                print("  " + line)
        elif question.startswith("/"):
            print("Unknown command. " + HELP)
        else:
            answer(chat, question, chat.model_type)


def main():
    parser = argparse.ArgumentParser(description="Q&A chatbot (OpenAI or Ollama)")
    parser.add_argument("--model", choices=config.MODEL_TYPES, help="openai or ollama (asked if left out)")
    parser.add_argument("--question", help="ask one question and exit")
    args = parser.parse_args()

    if args.question:
        ok = answer(Conversation(args.model or "openai"), args.question, args.model or "openai")
        sys.exit(0 if ok else 1)
    if not sys.stdin.isatty() and not args.model:
        print("Not an interactive terminal: use --question \"...\" --model openai|ollama, or run it in a terminal.")
        return
    interactive(args.model or choose_model())


if __name__ == "__main__":
    main()
