"""
PART 6 - Task 10: Final Conversational PDF Chatbot (command line)

  * accepts user questions                      * retrieves the relevant PDF chunks
  * maintains the conversation history          * answers follow-up questions (the question is rewritten with the history)

Modes
  python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py                       scripted demo (7 questions, with sources)
  python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py --interactive         your own questions
  python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py --question "..."      one question
  add  --pdf path/to/your.pdf  (repeatable) to chat with your own PDF(s) instead of data/pdfs/

Commands in --interactive mode:  /history  /sources  /reset  /help  /exit
The Streamlit chat interface (optional part of the task) is task10_streamlit_app.py.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import ingestion
import models
from history import describe
from rag import ConversationalRAG

HELP = "Commands: /history (show memory)   /sources (chunks used for the last answer)   /reset (forget)   /help   /exit"


def build_bot(pdfs):
    llm = models.get_llm()
    retriever = ingestion.retriever_for_pdfs(pdfs) if pdfs else ingestion.get_retriever()
    return ConversationalRAG(llm, retriever)


def show(turn):
    if turn.standalone != turn.question:
        print(f"  (searched the PDF for: {turn.standalone})")
    print(f"Bot: {turn.answer}")
    if turn.found and turn.sources:                       # sources only make sense for an answer that was found
        print(f"  sources: {'; '.join(turn.sources[:3])}")


def demo(bot):
    print("\nScripted demo: a conversation with follow-ups, a topic change and a return to the first topic.\n")
    for question in config.ASSISTANT_DEMO:
        print(f"You: {question}")
        show(bot.ask(question))
        print()
    print(f"Memory: {len(bot.history)} messages remembered (limit {config.MAX_HISTORY_MESSAGES} messages / ~{config.MAX_HISTORY_TOKENS} tokens); full transcript: {len(bot.log)} messages.")


def interactive(bot):
    print("\nAsk questions about the PDFs. " + HELP)
    while True:
        try:
            question = input("\nYou: ").strip()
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
        elif command == "/reset":
            bot.reset()
            print("Memory cleared.")
        elif command == "/history":
            for line in describe(bot.history.messages, 80) or ["(empty)"]:
                print("  " + line)
        elif command == "/sources":
            if bot.last is None:
                print("  (no question asked yet)")
            for d in (bot.last.docs if bot.last else []):
                print(f"  - {d.metadata.get('label')}")
        elif question.startswith("/"):
            print("Unknown command. " + HELP)
        else:
            try:
                show(bot.ask(question))
            except Exception as error:
                print(models.explain_error(error))


def main():
    parser = argparse.ArgumentParser(description="Conversational PDF chatbot")
    parser.add_argument("--interactive", action="store_true", help="chat with your own questions")
    parser.add_argument("--question", help="ask one question and exit")
    parser.add_argument("--pdf", action="append", help="use your own PDF file instead of data/pdfs (repeatable)")
    args = parser.parse_args()

    print("=" * 70 + "\nTASK 10: CONVERSATIONAL PDF CHATBOT\n" + "=" * 70)
    try:
        bot = build_bot(args.pdf)
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM / embedding model available.\n{error}")
    except (FileNotFoundError, ValueError) as error:
        models.fail(str(error))
    except Exception as error:
        models.fail(models.explain_error(error))
    print(f"LLM: {models.provider_label()}   |   embeddings: {models.embedding_name()}")

    try:
        if args.question:
            print(f"\nYou: {args.question}")
            show(bot.ask(args.question))
        elif args.interactive:
            interactive(bot)
        else:
            demo(bot)
    except Exception as error:
        models.fail(models.explain_error(error))


if __name__ == "__main__":
    main()
