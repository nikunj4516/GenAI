"""
PART 2 - Task 4: Ollama Setup

  1. Install Ollama                          https://ollama.com/download
  2. Pull an open-source model               ollama pull llama3
  3. Verify that the model is running locally

This script does step 3: it asks the local Ollama server which models are installed and sends one test message.

Run:  python PART2_Ollama_QA_Chatbot/task4_ollama_setup.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models


def main():
    print("=" * 70)
    print("TASK 4: OLLAMA SETUP")
    print("=" * 70)
    print("\nSetup commands (run once in a terminal):")
    print("  1. Install Ollama from https://ollama.com/download and start it")
    print(f"  2. ollama pull {config.OLLAMA_MODEL}")
    print("  3. ollama list        <- the model must appear here")

    print(f"\nChecking the Ollama server at {config.OLLAMA_BASE_URL} ...")
    try:
        installed = models.ollama_models()
    except models.ModelNotConfigured as error:
        models.fail(str(error))
    print(f"  server is running. Installed models: {', '.join(installed) or 'none'}")

    try:
        models.check_model("ollama")
    except models.ModelNotConfigured as error:
        models.fail(str(error))
    print(f"  model '{config.OLLAMA_MODEL}' is installed.")

    print("\nSending a test message to the local model ...")
    try:
        reply = models.get_chat_model("ollama").invoke("Reply with the single word: ready")
    except Exception as error:
        models.fail(models.explain_error(error))
    print(f"  model says: {reply.content.strip()}")
    print("\nTASK 4 COMPLETE: Ollama is running locally and the model answers (no internet or API key needed).")


if __name__ == "__main__":
    main()
