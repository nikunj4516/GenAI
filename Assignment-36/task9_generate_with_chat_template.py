"""
Task 9 - Generate responses with a HuggingFace-backed LLM using the ChatPromptTemplate.

  A) ChatPromptTemplate | ChatHuggingFace(Qwen2.5-0.5B-Instruct, local)   <- the chat template of the model is applied
  B) ChatPromptTemplate | HuggingFacePipeline(flan-t5-base, local)        <- a plain LLM: messages are flattened to text
  C) ChatPromptTemplate | ChatHuggingFace(Mistral-7B, Inference API)      <- only when HF_TOKEN is set

Run:  python PART3_Chat_Prompt_Template/task9_generate_with_chat_template.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chains
import config
import hf_models
import movies
import quality

ROLE_OF = {"system": "system", "human": "user", "ai": "assistant"}


def run(title, chain, items, prompt):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
    results = chains.run_inputs(chain, items, prompt_text_of=lambda inputs: prompt.invoke(inputs).to_string())
    for (inputs, _), result in zip(items, results):
        print(f"\n{inputs['title']} - {inputs['task']}")
        if result["error"]:
            print("  " + result["error"].replace("\n", "\n  "))
            return
        print(f"  answer : {quality.clip(result['answer'], 220) or '(no answer)'}")
        print(f"  facts  : {quality.words(result['answer'])} words, {result['seconds']:.1f}s, {result['flags']}")


def main():
    from langchain_core.output_parsers import StrOutputParser

    prompt = chains.chat_movie_prompt()
    items = movies.movie_inputs(count=4)

    chat = hf_models.get_local_chat_model()
    print("\nWhat the model really receives: the messages are written into the model's own chat format (its chat template):\n")
    messages = [{"role": ROLE_OF.get(m.type, m.type), "content": m.content} for m in prompt.invoke(items[0][0]).to_messages()]
    rendered = chat.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print("  " + rendered.replace("\n", "\n  ")[:600] + ("..." if len(rendered) > 600 else ""))

    run(f"A) {config.HF_CHAT_MODEL} (local chat model)", prompt | chat | StrOutputParser(), items, prompt)

    flat = prompt.invoke(items[0][0]).to_string()
    print("\nFor a plain LLM the same messages are flattened to one text like this:\n  " + flat.replace("\n", "\n  ")[:300] + "...")
    run(f"B) {config.HF_SEQ2SEQ_MODEL} (plain LLM, messages flattened)", prompt | hf_models.get_seq2seq_llm() | StrOutputParser(), items[:2], prompt)

    if hf_models.remote_ready():
        try:
            remote = hf_models.get_remote_chat_model()
        except SystemExit:
            return
        run(f"C) {hf_models.remote_label()}", prompt | remote | StrOutputParser(), items[:2], prompt)
    else:
        print("\n" + hf_models.remote_missing_message())


if __name__ == "__main__":
    main()
