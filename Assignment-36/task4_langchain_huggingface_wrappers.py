"""
Task 4 - Integrate a HuggingFace model with the LangChain wrappers.

  HuggingFacePipeline   runs a model on YOUR computer      (google/flan-t5-base)
  HuggingFaceEndpoint   calls a model on HuggingFace's servers; ChatHuggingFace gives it the chat interface (Mistral-7B)

Both are LangChain "Runnables": the same .invoke() / .batch() work whatever the model is.

Run:  python PART2_LangChain_Integration/task4_langchain_huggingface_wrappers.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import hf_models


def main():
    from langchain_core.language_models import BaseChatModel, BaseLLM
    from langchain_core.runnables import Runnable

    print("=" * 70 + "\nA) HuggingFacePipeline - local model\n" + "=" * 70)
    llm = hf_models.get_seq2seq_llm()
    print(f"\nWrapper class : {type(llm).__name__}   (a LangChain LLM: {isinstance(llm, BaseLLM)}, a Runnable: {isinstance(llm, Runnable)})")
    print(f"Model         : {llm.model_id}")

    prompt = "What is the capital of France?"
    answer, seconds = hf_models.timed(llm.invoke, prompt)
    print(f"\n.invoke()  -> a string\n  prompt : {prompt}\n  answer : {answer.strip()}   ({seconds:.1f}s)")

    prompts = ["What is the capital of Italy?", "What is 2 plus 3?"]
    answers, seconds = hf_models.timed(llm.batch, prompts)
    print(f"\n.batch()   -> a list of strings ({seconds:.1f}s)")
    for question, reply in zip(prompts, answers):
        print(f"  {question}  ->  {reply.strip()}")

    print("\n" + "=" * 70 + f"\nB) HuggingFaceEndpoint + ChatHuggingFace - {hf_models.remote_label()}\n" + "=" * 70)
    if not hf_models.remote_ready():
        print(hf_models.remote_missing_message())
    else:
        try:
            chat = hf_models.get_remote_chat_model()
            print(f"\nWrapper class : {type(chat).__name__} around {type(chat.llm).__name__}   (a LangChain chat model: {isinstance(chat, BaseChatModel)})")
            reply, seconds = hf_models.timed(chat.invoke, prompt)
            print(f".invoke()  -> a message ({type(reply).__name__})\n  answer : {reply.content.strip()}   ({seconds:.1f}s)")
        except Exception as error:      # noqa: BLE001
            print(hf_models.explain_error(error, config.HF_REMOTE_MODEL))

    print("\nSummary: an LLM returns a string, a chat model returns a message with .content. Both can sit in the same chain "
          "(next task), because a chain only needs a Runnable.")


if __name__ == "__main__":
    main()
