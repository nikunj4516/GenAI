"""
PART 2 - Task 4: Trimming Chat History

  1. A function that limits the number of past messages OR the total token length   -> history.py
  2. Trim older messages when the limit is exceeded
  3. Verify that the chatbot still responds correctly

Part A  trim functions on a sample conversation (no LLM): by count, by tokens, and LangChain's trim_messages
Part B  trimming inside the chatbot, with a SIMULATED model that records what it receives (no LLM):
        the number of messages sent to the model stays bounded however long the conversation is
Part C  the real LLM: it must still answer follow-ups (recent memory) and, by design, has forgotten the
        first message after it was trimmed

Run:  python PART2_Conversation_History/task4_trimming_chat_history.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import models
from chatbot import Chatbot
from history import count_tokens, describe, trim_by_count, trim_by_tokens, trim_history, trim_with_langchain
from prompts import TUTOR_PROMPT
from simulated import RecordingModel


def sample_conversation(pairs=5):
    messages = [SystemMessage(content="You are a Python tutor.")]
    for i in range(1, pairs + 1):
        messages.append(HumanMessage(content=f"Question {i}: tell me something about Python topic number {i}, please."))
        messages.append(AIMessage(content=f"Answer {i}: here is a short explanation of Python topic number {i}."))
    return messages


def show(title, messages):
    print(f"  {title}: {len(messages)} messages, ~{count_tokens(messages)} tokens")
    for line in describe(messages, 66):
        print("      " + line)


def part_a():
    print("\n" + "=" * 70)
    print("PART A: THE TRIM FUNCTIONS  (no LLM)")
    print("=" * 70)
    messages = sample_conversation()
    show("Original conversation (1 system + 5 question/answer pairs)", messages)

    print("\n  1) Limit the NUMBER of messages: trim_by_count(messages, 4)")
    show("keeps the last 4 chat messages + the system message", trim_by_count(messages, 4))

    print("\n  2) Odd limit: trim_by_count(messages, 5)  (the cut would start with an AI reply)")
    kept = trim_by_count(messages, 5)
    show("the orphaned AI message is dropped as well -> a complete pair is never split", kept)
    print(f"      first chat message is a HumanMessage: {isinstance(kept[1], HumanMessage)}")

    budget = 60
    print(f"\n  3) Limit the TOKENS: trim_by_tokens(messages, {budget})")
    kept = trim_by_tokens(messages, budget)
    show(f"oldest messages dropped until it fits {budget} tokens", kept)
    print(f"      fits the budget: {count_tokens(kept) <= budget}")

    print("\n  4) Both limits together: trim_history(messages, max_messages=6, max_tokens=60)")
    show("the stricter limit wins", trim_history(messages, max_messages=6, max_tokens=60))

    print(f"\n  5) Same as LangChain's own trim_messages?  (max_tokens={budget})")
    ours, theirs = trim_by_tokens(messages, budget), trim_with_langchain(messages, budget)
    same = [m.content for m in ours] == [m.content for m in theirs]
    print(f"      identical result: {same}   (ours: {len(ours)} messages, LangChain: {len(theirs)} messages)")
    print("      history.py has its own small version so the logic is visible; trim_with_langchain() is the built-in equivalent.")

    print("\n  6) Edge cases")
    print(f"      no limit given          -> {len(trim_history(messages))} messages (nothing removed)")
    print(f"      limit 0                 -> {len(trim_by_count(messages, 0))} message(s) left (only the system message)")
    print(f"      limit larger than list  -> {len(trim_by_count(messages, 100))} messages (nothing removed)")


def part_b():
    print("\n" + "=" * 70)
    print("PART B: TRIMMING INSIDE THE CHATBOT  (SIMULATED model, records what it receives)")
    print("=" * 70)
    model = RecordingModel()
    bot = Chatbot(model, TUTOR_PROMPT, max_messages=4)
    print("  Limit: 4 past messages (= 2 question/answer pairs). 8 questions are asked.\n")
    print(f"  {'turn':<6}{'past messages sent':<21}{'dropped after turn':<21}{'memory now':<13}{'model got in total'}")
    for i in range(1, 9):
        turn = bot.ask(f"Question number {i} about Python?")
        print(f"  {i:<6}{turn.sent_history:<21}{turn.dropped:<21}{turn.history_size:<13}{len(model.received[-1])} messages")
    sizes = [len(m) for m in model.received]
    print(f"\n  Largest request sent to the model: {max(sizes)} messages (1 system + at most 4 history + 1 new question).")
    print(f"  Full transcript kept for display (never sent): {len(bot.log)} messages; model memory: {len(bot.history)} messages.")
    print(f"  Bounded: {max(sizes) <= 6}   |   oldest remembered question: {bot.history.messages[0].content!r}")


def part_c():
    print("\n" + "=" * 70)
    print(f"PART C: DOES THE CHATBOT STILL RESPOND CORRECTLY?  ({models.provider_label()})")
    print("=" * 70)
    try:
        llm = models.get_llm()
    except models.ModelNotConfigured as error:
        print("  skipped - no LLM available.\n  " + str(error).replace("\n", "\n  "))
        return

    test = config.MEMORY_TEST
    passed = 0
    try:
        # a) small memory: the first message (order number) is trimmed away, recent context survives
        bot = Chatbot(llm, TUTOR_PROMPT, max_messages=4)
        bot.ask(test["fact"])
        for filler in test["filler"]:
            bot.ask(filler)
        print(f"\n  Limit 4 messages. After {1 + len(test['filler'])} turns the model remembers {len(bot.history)} messages "
              f"(the first one was dropped: {bot.history.messages[0].content != test['fact']}).")

        question, follow_up, expected = test["recent"]
        bot.ask(question)
        turn = bot.ask(follow_up)
        ok = any(word.lower() in turn.answer.lower() for word in expected)
        passed += ok
        print(f"\n  1) Recent memory ('{question}' -> '{follow_up}')\n     Bot: {turn.answer}\n     {'PASS' if ok else 'FAIL'}: the follow-up is answered about the right topic (expects one of {expected})")

        question, secret = test["old"]
        turn = bot.ask(question)
        ok = secret not in turn.answer
        passed += ok
        print(f"\n  2) Old memory ('{question}') - trimmed away on purpose\n     Bot: {turn.answer}\n     {'PASS' if ok else 'FAIL'}: it does not know the order number any more (no invented number)")

        # b) enough memory: the same question is answered
        bot = Chatbot(llm, TUTOR_PROMPT, max_messages=20)
        bot.ask(test["fact"])
        for filler in test["filler"]:
            bot.ask(filler)
        turn = bot.ask(question)
        ok = secret in turn.answer
        passed += ok
        print(f"\n  3) Same question with a limit of 20 messages\n     Bot: {turn.answer}\n     {'PASS' if ok else 'FAIL'}: the order number {secret} is still remembered")
    except Exception as error:
        models.fail_llm(error)

    print(f"\n  RESULT: {passed} / 3 checks passed.")
    print("  Trimming keeps the bot fast and bounded: it answers recent follow-ups correctly and forgets only what was cut.")
    print("  (These checks depend on the model's behaviour; read the answers if one fails.)")


def main():
    print("=" * 70)
    print("TASK 4: TRIMMING CHAT HISTORY")
    print("=" * 70)
    part_a()
    part_b()
    part_c()


if __name__ == "__main__":
    main()
