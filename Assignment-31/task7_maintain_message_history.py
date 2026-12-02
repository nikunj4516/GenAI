"""
PART 4 - Task 7: Maintain Message History

  1. Store the user message and the AI message after every interaction
  2. Pass the message history to the prompt using MessagesPlaceholder

ConversationalRAG (rag.py) does this in every turn:

    past = history.messages
    standalone = rewrite(question, past)                 # only when there is history
    docs = retriever(standalone)
    answer = RAG_PROMPT(context=docs, chat_history=past, question=question) -> LLM
    history.append(HumanMessage(question)); history.append(AIMessage(answer))     # 1. store both messages

Needs:  an LLM and embeddings (OpenAI key or Ollama), see .env.example
Run:    python PART4_Conversational_RAG_Chain/task7_maintain_message_history.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import ingestion
import models
from history import count_tokens, describe
from rag import ConversationalRAG

QUESTIONS = [
    "Which movie is about a paraplegic Marine sent to the moon Pandora?",
    "What is its rating?",
    "Explain more about the story.",
    "What about the movie Titanic?",
]


def main():
    print("=" * 70)
    print("TASK 7: MAINTAIN MESSAGE HISTORY")
    print("=" * 70)
    try:
        llm = models.get_llm()
        retriever = ingestion.get_retriever()
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM / embedding model available.\n{error}")
    except Exception as error:
        models.fail_llm(error)

    bot = ConversationalRAG(llm, retriever, max_messages=None, max_tokens=None)     # no trimming yet (Task 8)
    print(f"\nLLM: {models.provider_label()}   |   history is NOT trimmed in this task")

    try:
        for i, question in enumerate(QUESTIONS, start=1):
            turn = bot.ask(question)
            print(f"\nTurn {i}  You: {question}")
            if turn.standalone != question:
                print(f"        searched for: {turn.standalone}")
            print(f"        Bot: {turn.answer}")
            print(f"        sources: {', '.join(turn.sources) or '-'}")
            print(f"        history sent with this question: {turn.sent_history} messages | stored after the turn: {turn.history_size} messages")
    except Exception as error:
        models.fail_llm(error)

    print("\n" + "=" * 70)
    print(f"THE STORED HISTORY: {len(bot.history)} messages, about {count_tokens(bot.history.messages)} tokens")
    print("=" * 70)
    for line in describe(bot.history.messages, 70):
        print("  " + line)
    print("\nEvery turn appended one Human and one AI message, and the whole list went into the MessagesPlaceholder")
    print("of the next prompt. The history grows without limit here; Task 8 trims it.")


if __name__ == "__main__":
    main()
