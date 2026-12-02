"""Task 2: Basic Chat with ChatGroq.

  1. Send a simple prompt to ChatGroq
  2. Print the response
  3. Verify low-latency behaviour (total time, time to first token, tokens/second)

Run:  python "PART 1 — Groq Setup & Basic Chat/task2_basic_chat.py"
"""
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402

PROMPTS = [
    "Explain in one sentence why fast inference matters for chatbots.",
    "What is a vector database? Answer in two sentences.",
    "Give three tips for writing a good prompt.",
]


def main() -> int:
    print("=" * 70)
    print("TASK 2: Basic Chat with ChatGroq")
    print("=" * 70)
    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"Model: {config.GROQ_MODEL}\n")

    llm.invoke("Hi")  # warm-up: opens the connection so the timings below are representative

    latencies: list[float] = []
    for number, prompt in enumerate(PROMPTS, start=1):
        print(f"Prompt {number}: {prompt}")
        started = time.perf_counter()
        try:
            reply = llm.invoke(prompt)
        except Exception as exc:
            print(f"[FAIL] ChatGroq call failed ({type(exc).__name__}): {exc}")
            return 1
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        usage = getattr(reply, "usage_metadata", None) or {}
        out_tokens = usage.get("output_tokens")
        speed = f" | ~{out_tokens / elapsed:.0f} tokens/s" if out_tokens else ""
        print(f"Response: {str(reply.content).strip()}")
        print(f"Latency : {elapsed:.2f}s{speed}\n")

    print("-" * 70)
    print("Streaming test (what users see in the chat UI)")
    started = time.perf_counter()
    first_token = None
    pieces: list[str] = []
    try:
        for chunk in llm.stream("Name three benefits of streaming responses in a chatbot."):
            text = str(chunk.content or "")
            if text and first_token is None:
                first_token = time.perf_counter() - started
            pieces.append(text)
    except Exception as exc:
        print(f"[FAIL] Streaming failed ({type(exc).__name__}): {exc}")
        return 1
    total = time.perf_counter() - started
    print("".join(pieces).strip())
    print(f"\nTime to first token: {first_token:.2f}s | total: {total:.2f}s" if first_token is not None
          else "\n[WARN] The model streamed no text.")

    average = statistics.mean(latencies)
    print("\n" + "=" * 70)
    print(f"Average latency over {len(latencies)} prompts: {average:.2f}s "
          f"(threshold {config.LATENCY_THRESHOLD_SECONDS:.1f}s)")
    ok = average < config.LATENCY_THRESHOLD_SECONDS
    print(f"[{'PASS' if ok else 'WARN'}] low-latency behaviour"
          + ("" if ok else " - check your network, or try a smaller model via GROQ_MODEL"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
