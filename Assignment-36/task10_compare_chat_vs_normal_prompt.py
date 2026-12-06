"""
Task 10 - Compare the ChatPromptTemplate with a normal PromptTemplate.

The SAME words (role + job + movie from data/Movie_recommendation.csv) are given to the SAME models in two shapes:

  normal  PromptTemplate      one text:  "<role> <job> Movie: ... Description: ..."
  chat    ChatPromptTemplate  system message + human message

for  1) "chat LLM"  = Qwen2.5-0.5B-Instruct (a chat model: raw text vs its chat template)
     2) "seq2seq"   = flan-t5-base          (not a chat model: normal text vs the flattened "System: ... Human: ..." text)
     3) "remote"    = Mistral-7B-Instruct   (only when HF_TOKEN is set; a chat model: one human message vs system + human)

The table counts simple visible facts only. Read the answers yourself - the chat shape is not "always better".

Run:  python PART3_Chat_Prompt_Template/task10_compare_chat_vs_normal_prompt.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chains
import config
import hf_models
import movies
import quality


def variants():
    """[(label, chain, function that gives the text the model sees)] - the chain for every shape and model."""
    from langchain_core.output_parsers import StrOutputParser

    normal, chat_prompt = chains.normal_movie_prompt(), chains.chat_movie_prompt()
    parser = StrOutputParser()
    qwen_llm, qwen_chat, t5 = hf_models.get_pipeline_llm(), hf_models.get_local_chat_model(), hf_models.get_seq2seq_llm()
    items = [
        ("chat LLM + PromptTemplate (raw text)", normal | qwen_llm | parser, lambda i: normal.invoke(i).to_string()),
        ("chat LLM + ChatPromptTemplate (chat template)", chat_prompt | qwen_chat | parser, lambda i: chat_prompt.invoke(i).to_string()),
        ("seq2seq + PromptTemplate", normal | t5 | parser, lambda i: normal.invoke(i).to_string()),
        ("seq2seq + ChatPromptTemplate (flattened)", chat_prompt | t5 | parser, lambda i: chat_prompt.invoke(i).to_string()),
    ]
    if hf_models.remote_ready():
        try:
            remote = hf_models.get_remote_chat_model()
            items += [
                ("remote   + PromptTemplate (1 human msg)", normal | remote | parser, lambda i: normal.invoke(i).to_string()),
                ("remote   + ChatPromptTemplate (sys+human)", chat_prompt | remote | parser, lambda i: chat_prompt.invoke(i).to_string()),
            ]
        except SystemExit:
            pass
    else:
        print("\n" + hf_models.remote_missing_message())
    return items


def main():
    items = movies.movie_inputs(count=4)
    normal, chat_prompt = chains.normal_movie_prompt(), chains.chat_movie_prompt()

    print(f"Models: chat LLM = {config.HF_CHAT_MODEL}, seq2seq = {config.HF_SEQ2SEQ_MODEL}, remote = {hf_models.remote_label()}")
    print("\n" + "=" * 70 + "\nThe two prompt shapes for the first input\n" + "=" * 70)
    print("\nPromptTemplate -> ONE text:\n  " + normal.invoke(items[0][0]).to_string().replace("\n", "\n  ")[:420] + "...")
    print("\nChatPromptTemplate -> messages:")
    for message in chat_prompt.invoke(items[0][0]).to_messages():
        print(f"  [{message.type}] {message.content[:110].replace(chr(10), ' ')}...")

    table = {}
    answers = {}
    for label, chain, shown in variants():
        results = chains.run_inputs(chain, items, prompt_text_of=shown)
        table[label], answers[label] = results, results
        if any(r["error"] for r in results):
            print("\n" + label + ":\n  " + next(r["error"] for r in results if r["error"]).replace("\n", "\n  "))

    print("\n" + "=" * 70 + "\nANSWERS\n" + "=" * 70)
    for number, (inputs, _) in enumerate(items, start=1):
        print(f"\n[{number}] {inputs['title']} - {inputs['task']}")
        for label, results in answers.items():
            result = results[number - 1]
            text = quality.clip(result["answer"], 150) if not result["error"] else "(error)"
            print(f"  {label:<50}{text or '(no answer)'}")

    print("\n" + "=" * 70 + "\nOVERVIEW\n" + "=" * 70)
    print(f"\n{'variant':<52}{'no flag':>8}{'avg words':>11}{'seconds':>9}")
    for label, results in table.items():
        done = [r for r in results if not r["error"]]
        if not done:
            print(f"{label:<52}{'-':>8}{'-':>11}{'-':>9}   (failed, see above)")
            continue
        ok = sum(1 for r in done if r["flags"] == "ok")
        words = sum(quality.words(r["answer"]) for r in done) / len(done)
        print(f"{label:<52}{f'{ok}/{len(done)}':>8}{words:>11.0f}{sum(r['seconds'] for r in done):>9.0f}")

    print("\nHow to read this:")
    print("  - Compare each PromptTemplate row with the ChatPromptTemplate row of the SAME model.")
    print("  - A chat model was trained on its chat format, so the chat shape is often followed more closely;")
    print("    a model that is not a chat model (flan-t5) only ever sees the flattened text. Check whether your answers show this.")
    print("  - Small models vary a lot between prompts; four inputs are a hint, not a proof.")


if __name__ == "__main__":
    main()
