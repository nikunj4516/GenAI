"""
PART 4 - Task 8: Trimming Chat History

  1. Limit the history by the number of messages OR by the token length
  2. Trim the oldest messages when the limit is exceeded

The trim functions are in history.py and are used by ConversationalRAG after every turn.

Part A  the trim functions on a sample conversation (no LLM)
Part B  trimming inside the RAG chatbot, with a SIMULATED model and a fake retriever (no LLM): the number of
        messages sent to the model stays bounded however long the conversation is
Part C  the real chatbot: a follow-up about the FIRST movie works with a large memory and fails (honestly, with
        "I don't know") when that first turn has been trimmed away

Run:  python PART4_Conversational_RAG_Chain/task8_trimming_chat_history.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

import ingestion
import models
from history import count_tokens, describe, trim_by_count, trim_by_tokens, trim_history, trim_with_langchain
from rag import ConversationalRAG
from simulated import RecordingModel


def sample_conversation(pairs=5):
    messages = [SystemMessage(content="You are a movie guide assistant.")]
    for i in range(1, pairs + 1):
        messages.append(HumanMessage(content=f"Question {i}: tell me about movie number {i}, please."))
        messages.append(AIMessage(content=f"Answer {i}: here are the facts about movie number {i}."))
    return messages


def show(title, messages):
    print(f"  {title}: {len(messages)} messages, ~{count_tokens(messages)} tokens")
    for line in describe(messages, 62):
        print("      " + line)


def part_a():
    print("\n" + "=" * 70)
    print("PART A: THE TRIM FUNCTIONS  (no LLM)")
    print("=" * 70)
    messages = sample_conversation()
    show("Original (1 system message + 5 question/answer pairs)", messages)
    print("\n  1) By NUMBER of messages: trim_by_count(messages, 4)")
    show("last 4 chat messages (+ the system message)", trim_by_count(messages, 4))
    print("\n  2) By NUMBER, odd limit 5: the cut would start with an AI reply")
    kept = trim_by_count(messages, 5)
    show("the orphaned AI message is dropped too, a pair is never split", kept)
    budget = 55
    print(f"\n  3) By TOKEN length: trim_by_tokens(messages, {budget})")
    kept = trim_by_tokens(messages, budget)
    show(f"oldest messages dropped until it fits {budget} tokens", kept)
    print(f"      fits the budget: {count_tokens(kept) <= budget}")
    print("\n  4) Both limits: trim_history(messages, max_messages=6, max_tokens=55)  ->  the stricter one wins")
    print(f"      result: {len(trim_history(messages, 6, 55))} messages")
    ours, theirs = trim_by_tokens(messages, budget), trim_with_langchain(messages, budget)
    print(f"\n  5) Same as LangChain's trim_messages? {[m.content for m in ours] == [m.content for m in theirs]}")


def part_b():
    print("\n" + "=" * 70)
    print("PART B: TRIMMING INSIDE THE RAG CHATBOT  (SIMULATED model + fake retriever, no LLM)")
    print("=" * 70)
    model = RecordingModel()
    fake_retriever = RunnableLambda(lambda q: [Document(page_content="Title: Demo\nA demo chunk.", metadata={"label": "demo.pdf p.1: Demo"})])
    bot = ConversationalRAG(model, fake_retriever, max_messages=4, rewrite=False)
    print("  Limit: 4 past messages (2 question/answer pairs). 8 questions are asked.\n")
    print(f"  {'turn':<6}{'past messages sent':<21}{'dropped after turn':<21}{'memory now':<13}{'model received'}")
    for i in range(1, 9):
        turn = bot.ask(f"Question number {i} about a movie?")
        print(f"  {i:<6}{turn.sent_history:<21}{turn.dropped:<21}{turn.history_size:<13}{len(model.received[-1])} messages")
    biggest = max(len(m) for m in model.received)
    print(f"\n  Largest request: {biggest} messages (1 system + at most 4 history + 1 question). Bounded: {biggest <= 6}")
    print(f"  Full transcript (display only, never sent): {len(bot.log)} messages | model memory: {len(bot.history)} messages")


def part_c():
    print("\n" + "=" * 70)
    print(f"PART C: DOES TRIMMING CHANGE THE ANSWER?  ({models.provider_label()})")
    print("=" * 70)
    try:
        llm = models.get_llm()
        retriever = ingestion.get_retriever(verbose=False)
    except models.ModelNotConfigured as error:
        print("  skipped - no LLM available.\n  " + str(error).replace("\n", "\n  "))
        return
    except Exception as error:
        models.fail_llm(error)

    test = config.TRIM_TEST
    results = {}
    try:
        for label, limit in (("large memory (8 messages)", 8), ("tiny memory (2 messages)", 2)):
            bot = ConversationalRAG(llm, retriever, max_messages=limit, max_tokens=None)
            for question in test["turns"]:
                bot.ask(question)
            turn = bot.ask(test["question"])
            results[label] = turn
            print(f"\n  {label}: after {len(test['turns'])} movie questions the model remembers {len(bot.history) - 2} past messages")
            print(f"    Q: {test['question']}")
            print(f"    searched for: {turn.standalone}")
            print(f"    A: {turn.answer}")
    except Exception as error:
        models.fail_llm(error)

    big, small = results["large memory (8 messages)"], results["tiny memory (2 messages)"]
    ok_big = test["expected"] in big.answer
    ok_small = test["expected"] not in small.answer
    print(f"\n  {'PASS' if ok_big else 'FAIL'}: with the large memory the first movie is found (expects '{test['expected']}')")
    print(f"  {'PASS' if ok_small else 'FAIL'}: with the tiny memory the first movie is gone, so its runtime ({test['expected']}) is not in the answer")
    print("  Trimming saves tokens but removes old context. A good bot then says it does not know, or answers about a movie")
    print("  it still remembers; read the second answer to see which of the two happened.")
    print("  (These checks depend on the model's behaviour; read the answers if one fails.)")


def main():
    print("=" * 70)
    print("TASK 8: TRIMMING CHAT HISTORY")
    print("=" * 70)
    part_a()
    part_b()
    part_c()


if __name__ == "__main__":
    main()
