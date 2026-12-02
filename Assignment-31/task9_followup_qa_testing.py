"""
PART 5 - Task 9: Follow-Up Q&A Testing

Every scenario has three turns:  1. an initial question from the PDF   2. a follow-up that refers to the previous answer
3. a clarification question.   For every turn the test verifies

  * the answer contains an expected fact                              (keyword check)
  * for follow-ups: the question used for retrieval names the movie   (the context was PRESERVED)
  * the retrieved chunks include the right movie                      (source check)
  * the answer is supported by the retrieved PDF text                 (LLM judge: grounded)

Then it asks questions that are NOT in the PDFs (must be answered with "I don't know") and compares the chatbot with and
without the question-rewriting step.

The checks are strong signals, not proof: a keyword FAIL can also mean different wording, so read the answer.

Run:  python PART5_Multi_Turn_Testing/task9_followup_qa_testing.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import ingestion
import models
from rag import ConversationalRAG, is_not_found, judge_grounded


def has_any(text, words):
    return any(w.lower() in text.lower() for w in words)


def main():
    print("=" * 70)
    print("TASK 9: FOLLOW-UP Q&A TESTING")
    print("=" * 70)
    try:
        llm = models.get_llm()
        retriever = ingestion.get_retriever()
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM / embedding model available.\n{error}")
    except Exception as error:
        models.fail_llm(error)
    print(f"LLM: {models.provider_label()}\n")

    results = []                                       # (name, passed)

    def check(name, passed):
        results.append((name, bool(passed)))
        return "PASS" if passed else "FAIL"

    try:
        for scenario in config.SCENARIOS:
            print("-" * 70 + f"\nSCENARIO: {scenario['name']}\n" + "-" * 70)
            bot = ConversationalRAG(llm, retriever)
            for number, turn in enumerate(scenario["turns"], start=1):
                result = bot.ask(turn["question"])
                print(f"\nTurn {number} ({turn['kind']})\n  You: {turn['question']}")
                if result.standalone != turn["question"]:
                    print(f"  searched for: {result.standalone}")
                print(f"  Bot: {result.answer}\n  sources: {', '.join(result.sources) or '-'}")
                label = f"{scenario['name'].split(':')[0]} turn {number}"
                print(f"  {check(label + ' answer has the expected fact', has_any(result.answer, turn['expected_any']))}"
                      f"  answer contains one of {turn['expected_any']}")
                print(f"  {check(label + ' right source retrieved', any(turn['source_title'] in d.metadata.get('titles', []) for d in result.docs))}"
                      f"  a retrieved chunk is about '{turn['source_title']}'")
                if turn.get("standalone_must_mention"):
                    print(f"  {check(label + ' context preserved', turn['standalone_must_mention'].lower() in result.standalone.lower())}"
                          f"  the standalone question mentions '{turn['standalone_must_mention']}'")
                print(f"  {check(label + ' grounded', judge_grounded(llm, result.docs, result.answer))}  every fact is supported by the retrieved PDF text (LLM judge)")

        print("\n" + "-" * 70 + "\nQUESTIONS THAT ARE NOT IN THE PDFs (the bot must say it does not know)\n" + "-" * 70)
        for question in config.UNKNOWN_QUESTIONS:
            result = ConversationalRAG(llm, retriever).ask(question)
            print(f"\n  You: {question}\n  Bot: {result.answer}")
            print(f"  {check('unknown: ' + question, is_not_found(result.answer))}  answered \"I don't know\" instead of guessing")

        print("\n" + "-" * 70 + "\nWITH vs WITHOUT QUESTION REWRITING (the same follow-up)\n" + "-" * 70)
        scenario = config.SCENARIOS[0]
        for rewrite in (False, True):
            bot = ConversationalRAG(llm, retriever, rewrite=rewrite)
            bot.ask(scenario["turns"][0]["question"])
            result = bot.ask(scenario["turns"][1]["question"])
            found = any("Avatar" in d.metadata.get("titles", []) for d in result.docs)
            print(f"\n  rewrite={rewrite!s:<5}  searched for: {result.standalone!r}\n    Avatar retrieved: {found}\n    Bot: {result.answer}")
            if rewrite:
                print(f"  {check('rewriting finds the right chunks', found)}")
    except Exception as error:
        models.fail_llm(error)

    passed = sum(ok for _, ok in results)
    print("\n" + "=" * 70)
    print(f"SUMMARY: {passed} / {len(results)} checks passed")
    for name, ok in results:
        if not ok:
            print(f"  FAIL  {name}")
    print("=" * 70)
    print("A FAIL is a prompt to read the answer above: the model may have used other words, or retrieval may have missed.")


if __name__ == "__main__":
    main()
