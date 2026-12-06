"""
Task 1 - Load a HuggingFace model (google/flan-t5-base and mistralai/Mistral-7B-Instruct).

  A) google/flan-t5-base is small (about 250 million parameters): it is downloaded once and runs on your own CPU.
  B) Mistral-7B-Instruct has about 7 billion parameters (about 14 GB in 16-bit): most laptops cannot load it, so it is
     used through the HuggingFace Inference API. Nothing is downloaded; the script only checks that the model is served.

Run:  python PART1_HuggingFace_Basics/task1_load_huggingface_model.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import hf_models

MISTRAL_PARAMETERS = 7.25e9           # approximate size of Mistral-7B


def main():
    print("=" * 70 + f"\nA) Loading {config.HF_SEQ2SEQ_MODEL} with transformers (local)\n" + "=" * 70)
    tokenizer, model = hf_models.load_raw_seq2seq()

    parameters = sum(p.numel() for p in model.parameters())
    first = next(model.parameters())
    print(f"\nModel class      : {type(model).__name__}  (an encoder-decoder, 'text2text' model)")
    print(f"Parameters       : {parameters / 1e6:.0f} million")
    print(f"Weights          : {first.dtype}, about {parameters * first.element_size() / 1e9:.2f} GB in memory")
    print(f"Running on       : {hf_models.device_name()}")
    print(f"Tokenizer        : {type(tokenizer).__name__}, vocabulary of {len(tokenizer):,} tokens")

    sentence = "HuggingFace models can run on your own computer."
    ids = tokenizer(sentence)["input_ids"]
    print(f"\nHow the text is seen by the model:\n  text   : {sentence}")
    print(f"  tokens : {tokenizer.convert_ids_to_tokens(ids)}")
    print(f"  ids    : {ids}")

    print("\n" + "=" * 70 + f"\nB) {config.HF_REMOTE_MODEL} through the HuggingFace Inference API\n" + "=" * 70)
    print(f"Local size would be about {MISTRAL_PARAMETERS * 2 / 1e9:.0f} GB (7.25 billion parameters x 2 bytes) - too large to load here, "
          "so it is used remotely.")
    if not hf_models.remote_ready():
        print("\n" + hf_models.remote_missing_message())
        return
    print(f"\nHF_TOKEN found. Asking the Hub whether '{config.HF_REMOTE_MODEL}' is served by an Inference Provider...")
    state, detail = hf_models.remote_status()
    print(f"  status : {state}  ({detail})")
    if state == "not served":
        print("  -> Set HF_REMOTE_MODEL in .env to a model that shows an 'Inference Providers' box on its Hub page.")
    elif state == "served":
        print("  -> Ready: Task 2 and the later tasks will call it.")


if __name__ == "__main__":
    main()
