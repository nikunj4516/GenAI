"""
Task 2 - Basic CodeLlama interaction.

The same two prompts are sent in the two ways the assignment allows:
  A) the Ollama Python package   (ollama.Client.chat, the answer is streamed while it is written)
  B) the LangChain wrapper       (ChatOllama.invoke)
Prompts: "Write a Python function to check prime numbers" and "Explain this code" (+ a short piece of code that works on
data/Movie_recommendation.csv, because "Explain this code" needs some code to explain).

Run:  python PART1_CodeLlama_Ollama/task2_basic_interaction.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import models
import samples

PROMPTS = [
    ("Write a Python function to check prime numbers", samples.PRIME_PROMPT),
    ("Explain this code", f"{samples.EXPLAIN_REQUEST}:\n\n{samples.EXPLAIN_CODE}"),
]


def ask_with_ollama_package(prompt):
    """A) ollama Python package. Prints the answer while it is generated and returns (text, seconds)."""
    import ollama

    client = ollama.Client(host=config.OLLAMA_BASE_URL, timeout=config.OLLAMA_TIMEOUT)
    started, parts = time.time(), []
    options = {"temperature": config.OLLAMA_TEMPERATURE, "num_ctx": config.OLLAMA_NUM_CTX, "num_predict": config.OLLAMA_MAX_TOKENS}
    for chunk in client.chat(model=config.OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}], options=options, stream=True):
        piece = chunk["message"]["content"]
        parts.append(piece)
        print(piece, end="", flush=True)
    print()
    return "".join(parts), time.time() - started


def ask_with_langchain(prompt):
    """B) LangChain ChatOllama. Returns (text, seconds)."""
    llm = models.get_chat_model(check=False)
    started = time.time()
    return models.answer_text(llm.invoke(prompt)), time.time() - started


def main():
    try:
        models.check_model()
    except models.ModelNotConfigured as error:
        models.fail(str(error))

    for label, prompt in PROMPTS:
        print("\n" + "#" * 70 + f"\n# Prompt: {label}\n" + "#" * 70)
        print("\n" + "=" * 70 + f"\nA) Ollama Python package - {config.OLLAMA_MODEL}\n" + "=" * 70)
        try:
            _, seconds = ask_with_ollama_package(prompt)
            print(f"\n({seconds:.1f}s)")
        except Exception as error:      # noqa: BLE001
            print(models.explain_error(error))

        print("\n" + "=" * 70 + f"\nB) LangChain ChatOllama - {config.OLLAMA_MODEL}\n" + "=" * 70)
        try:
            text, seconds = ask_with_langchain(prompt)
            print(text.strip())
            print(f"\n({seconds:.1f}s)")
        except Exception as error:      # noqa: BLE001
            print(models.explain_error(error))

    print("\nNotice: a plain prompt gives no guarantee about the structure of the answer (it may start with chatter, have no code "
          "block, or be hard to scan). Task 3 and Task 5 add prompt templates for that.")


if __name__ == "__main__":
    main()
