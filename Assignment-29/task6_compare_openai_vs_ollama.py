"""
PART 2 - Task 6: Compare OpenAI vs Ollama Outputs

  1. Response quality   2. Latency   3. Cost   4. Privacy

The same five questions go to both models through the same prompt. For every model that is available the script
prints each answer and MEASURES the response time. Quality is for you to judge (read the answers side by side);
cost and privacy follow from how the models run, and are written down at the end and in task6_comparison.md.

Run:  python PART2_Ollama_QA_Chatbot/task6_compare_openai_vs_ollama.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import time

import models
from qa import BASIC_PROMPT, build_chain


def run(model_type):
    chain = build_chain(model_type, BASIC_PROMPT)
    results = []
    for question in config.QUESTIONS:
        started = time.perf_counter()
        answer = chain.invoke({"question": question}).strip()
        results.append((answer, time.perf_counter() - started))
    return results


def main():
    print("=" * 70)
    print("TASK 6: COMPARE OPENAI vs OLLAMA")
    print("=" * 70)
    results = {}
    for model_type in config.MODEL_TYPES:
        ok, reason = models.is_available(model_type)
        if not ok:
            print(f"\n[{model_type}] skipped - not available.\n  " + reason.replace("\n", "\n  "))
            continue
        try:
            results[model_type] = run(model_type)
        except Exception as error:
            print(f"\n[{model_type}] failed.\n  " + models.explain_error(error).replace("\n", "\n  "))

    for number, question in enumerate(config.QUESTIONS):
        print(f"\nQ{number + 1}: {question}")
        for model_type, rows in results.items():
            answer, seconds = rows[number]
            print(f"  {model_type:<7}({seconds:5.1f}s): {' '.join(answer.split())}")

    print("\n" + "-" * 70)
    print("1) Response quality (judge by reading the answers above)")
    print("   Large cloud models are usually stronger on reasoning, rare facts and long answers; a local 8B model such as")
    print("   llama3 is good for everyday questions but more likely to be wrong or vague on hard ones.")
    print("2) Latency (measured)")
    if results:
        for model_type, rows in results.items():
            times = [s for _, s in rows]
            print(f"   {model_type:<7}average {sum(times) / len(times):.1f}s per answer, slowest {max(times):.1f}s")
        if len(results) < 2:
            print("   (only one model was available, so there is nothing to compare yet)")
    else:
        print("   no model was available, nothing measured")
    print("   OpenAI time = network + provider queue. Ollama time depends on your CPU/GPU and is slow without a GPU, but")
    print("   the first call also loads the model into memory.")
    print("3) Cost: OpenAI is billed per token; Ollama has no per-request fee (you pay with your own hardware and power).")
    print("4) Privacy: OpenAI receives your prompts (see its data policy); with Ollama the text never leaves your machine.")
    print("\nSee PART2_Ollama_QA_Chatbot/task6_comparison.md for the short written answers.")


if __name__ == "__main__":
    main()
