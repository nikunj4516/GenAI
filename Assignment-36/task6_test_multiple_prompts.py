"""
Task 6 - Test the HuggingFace chain with multiple prompts.

The chain from Task 5 (prompt | model | parser) is run for 9 different prompts: 5 general ones (facts, translation, explanation,
creative writing) and 4 built from data/Movie_recommendation.csv. The chain code does not change - only the input does.

Run:  python PART2_LangChain_Integration/task6_test_multiple_prompts.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chains
import config
import hf_models
import movies
import quality


def all_prompts():
    movie_prompts = movies.movie_prompts()
    return config.GENERAL_PROMPTS + movie_prompts[:3] + movie_prompts[-1:]


def test(name, chain):
    items = [({"question": prompt}, expected) for prompt, expected in all_prompts()]
    results = chains.run_inputs(chain, items, prompt_text_of=lambda inputs: inputs["question"])
    print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
    for number, ((inputs, _), result) in enumerate(zip(items, results), start=1):
        print(f"\n[{number}] {quality.clip(inputs['question'], 100)}")
        if result["error"]:
            print("    " + result["error"].replace("\n", "\n    "))
            break
        print(f"    answer : {quality.clip(result['answer'], 200) or '(no answer)'}")
        print(f"    facts  : {quality.words(result['answer'])} words, {result['seconds']:.1f}s, {result['flags']}")
    done = [r for r in results if not r["error"]]
    print(f"\n{len(done)}/{len(items)} prompts answered, {sum(1 for r in done if r['flags'] == 'ok')} without a flag, "
          f"{sum(r['seconds'] for r in done):.0f}s in total")


def main():
    local = chains.question_chain(hf_models.get_seq2seq_llm())
    test(f"{config.HF_SEQ2SEQ_MODEL} (local, through the chain)", local)

    if hf_models.remote_ready():
        test(f"{hf_models.remote_label()} (same chain, other model)", chains.question_chain(hf_models.get_remote_chat_model()))
    else:
        print("\n" + hf_models.remote_missing_message())

    print("\nThe flags only check simple visible things (empty, copied prompt, repetition, expected word). Read the answers too.")


if __name__ == "__main__":
    main()
