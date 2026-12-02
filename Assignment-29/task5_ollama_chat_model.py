"""
PART 2 - Task 5: Ollama Chat Model with LangChain

  1. Initialize the Ollama chat model with LangChain (ChatOllama)
  2. Use the SAME prompt template as the OpenAI chatbot (qa.BASIC_PROMPT)
  3. Generate responses from the Ollama model

Only the model object changes; prompt and chain code are identical to Task 2.

Run:  python PART2_Ollama_QA_Chatbot/task5_ollama_chat_model.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

import models
from qa import BASIC_PROMPT, build_chain


def main():
    print("=" * 70)
    print("TASK 5: OLLAMA CHAT MODEL WITH LANGCHAIN")
    print("=" * 70)
    try:
        llm = models.get_chat_model("ollama")
    except models.ModelNotConfigured as error:
        models.fail(str(error))
    print(f"\nModel: {models.label('ollama')}  ({type(llm).__name__}, server {config.OLLAMA_BASE_URL})")
    print("Prompt template: the same BASIC_PROMPT as Task 2 (system message + human message)")

    chain = build_chain("ollama", BASIC_PROMPT, llm=llm)
    answered = 0
    for number, question in enumerate(config.QUESTIONS, start=1):
        print(f"\nQ{number}: {question}")
        try:
            answer = chain.invoke({"question": question}).strip()
        except Exception as error:
            models.fail(models.explain_error(error))
        print(f"A{number}: {answer}")
        answered += bool(answer)
    print(f"\nTASK 5 COMPLETE: {answered}/{len(config.QUESTIONS)} questions answered by the local model.")


if __name__ == "__main__":
    main()
