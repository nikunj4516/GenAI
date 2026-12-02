"""
PART 3 - Task 7: Model Switch Logic

  1. The function  get_answer(question, model_type="openai")  returns the answer of the selected model
  2. Switch between OpenAI and Ollama

The function lives in qa.py (so the CLI and Streamlit apps use the very same code); this task demonstrates it:
the same question goes to both models, and invalid input is rejected with a clear message.

Run:  python PART3_Unified_QA_App/task7_model_switch.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from qa import get_answer

QUESTION = "In one sentence, what is machine learning?"


def main():
    print("=" * 70)
    print("TASK 7: MODEL SWITCH LOGIC")
    print("=" * 70)
    print("\ndef get_answer(question, model_type=\"openai\"):   # qa.py")
    print("    # validates model_type, builds  prompt | chat model | parser,  returns the answer text\n")

    print("--- Input checks (no model needed) ---")
    for bad_args in (("", "openai"), ("Hi", "gemini")):
        try:
            get_answer(*bad_args)
        except ValueError as error:
            print(f"  get_answer{bad_args!r:<22} -> ValueError: {error}")

    print(f"\n--- The same question with both models:  {QUESTION!r} ---")
    answered = 0
    for model_type in ("openai", "ollama"):
        try:
            answer = get_answer(QUESTION, model_type=model_type)
            print(f"\n  get_answer(question, model_type='{model_type}')  [{models.label(model_type)}]\n    {answer}")
            answered += 1
        except models.ModelNotConfigured as error:
            print(f"\n  get_answer(question, model_type='{model_type}')  -> not available\n    " + str(error).replace("\n", "\n    "))
        except Exception as error:
            print(f"\n  get_answer(question, model_type='{model_type}')  -> failed\n    " + models.explain_error(error).replace("\n", "\n    "))

    print(f"\nThe default model_type is 'openai': get_answer(question) = {models.label('openai')}")
    print(f"TASK 7 COMPLETE: {answered}/2 models answered (a model that is not set up is reported, not hidden).")


if __name__ == "__main__":
    main()
