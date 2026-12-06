"""
Task 2 - Generate a response for a simple prompt.

The same question is answered in three ways, without LangChain yet:
  A) the transformers `pipeline` (the easy way)
  B) tokenizer -> model.generate -> decode (what the pipeline does inside)
  C) Mistral-7B-Instruct through huggingface_hub.InferenceClient (only when HF_TOKEN is set)

Run:  python PART1_HuggingFace_Basics/task2_generate_simple_prompt.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import hf_models


def main():
    prompt = config.SIMPLE_PROMPT
    print(f"Prompt: {prompt}\n")

    print("=" * 70 + f"\nA) transformers pipeline - {config.HF_SEQ2SEQ_MODEL}\n" + "=" * 70)
    from transformers import pipeline

    hf_models.require_text2text_pipeline()
    tokenizer, model = hf_models.load_raw_seq2seq()
    generator = pipeline("text2text-generation", model=model, tokenizer=tokenizer, device=hf_models.device_index())
    result, seconds = hf_models.timed(generator, prompt, max_new_tokens=config.HF_MAX_NEW_TOKENS, do_sample=False)
    print(f"Answer ({seconds:.1f}s): {result[0]['generated_text']}")

    print("\n" + "=" * 70 + "\nB) The same thing step by step\n" + "=" * 70)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    inputs.pop("token_type_ids", None)
    print(f"1. tokenize   : {inputs['input_ids'].shape[1]} input tokens")
    output_ids = model.generate(**inputs, max_new_tokens=config.HF_MAX_NEW_TOKENS, do_sample=False)
    print(f"2. generate   : {output_ids.shape[1]} output tokens (greedy decoding, do_sample=False, so the answer is repeatable)")
    print(f"3. decode     : {tokenizer.decode(output_ids[0], skip_special_tokens=True)}")

    print("\n" + "=" * 70 + f"\nC) {hf_models.remote_label()}\n" + "=" * 70)
    if not hf_models.remote_ready():
        print(hf_models.remote_missing_message())
        return
    try:
        answer, seconds = hf_models.generate_remote(prompt)
        print(f"Answer ({seconds:.1f}s): {answer.strip()}")
    except Exception as error:      # noqa: BLE001
        print(hf_models.explain_error(error, config.HF_REMOTE_MODEL))


if __name__ == "__main__":
    main()
