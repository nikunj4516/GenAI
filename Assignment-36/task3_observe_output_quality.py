"""
Task 3 - Observe the output quality.

Eight prompts (5 general ones + 3 built from data/Movie_recommendation.csv) are sent to flan-t5-base and, when HF_TOKEN is set,
to Mistral-7B-Instruct. For every answer the script prints simple facts a person would also notice: is it empty, does it copy
the prompt, does it repeat itself, does it contain the expected word (when the prompt has a known answer).

The numbers do NOT say "good" or "bad" - read the answers yourself and write your own observation.

Run:  python PART1_HuggingFace_Basics/task3_observe_output_quality.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import hf_models
import movies
import quality


def prompts():
    movie_prompts = movies.movie_prompts()
    return config.GENERAL_PROMPTS + [movie_prompts[0], movie_prompts[1], movie_prompts[-1]]


def collect(name, ask):
    rows = []
    for number, (prompt, expected) in enumerate(prompts(), start=1):
        try:
            answer, seconds = ask(prompt)
            rows.append((number, prompt, answer.strip(), seconds, quality.flags(answer, prompt, expected)))
        except Exception as error:      # noqa: BLE001
            rows.append((number, prompt, "", 0.0, "ERROR"))
            print(hf_models.explain_error(error, name))
            break                         # the same error would repeat for every prompt
    return rows


def show(name, rows):
    print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
    for number, prompt, answer, seconds, flags in rows:
        print(f"\n[{number}] {quality.clip(prompt, 100)}")
        print(f"    answer : {quality.clip(answer, 200) or '(no answer)'}")
        print(f"    facts  : {quality.words(answer)} words, {seconds:.1f}s, {flags}")


def main():
    results = {}
    results[config.HF_SEQ2SEQ_MODEL + " (local)"] = collect(config.HF_SEQ2SEQ_MODEL, hf_models.generate_raw)
    if hf_models.remote_ready():
        results[hf_models.remote_label()] = collect(config.HF_REMOTE_MODEL, hf_models.generate_remote)
    else:
        print(hf_models.remote_missing_message() + "\n")

    for name, rows in results.items():
        show(name, rows)

    print("\n" + "=" * 70 + "\nOVERVIEW (how many answers had no flag)\n" + "=" * 70)
    for name, rows in results.items():
        good = sum(1 for r in rows if r[4] == "ok")
        print(f"  {name:<66}{good}/{len(rows)} answers without a flag, {sum(r[3] for r in rows):.0f}s in total")

    print("\nWhat to look at when you write your observation:")
    print("  - Is each answer correct and complete, or only partly true / cut off?")
    print("  - Does it follow the instruction (one sentence, translation, poem) or just continue the text?")
    print("  - Does a bigger model (Mistral) behave differently from the small local one? Compare time and wording.")
    print("  - Do the 'ok' flags agree with your own reading? (they only check simple, visible things)")


if __name__ == "__main__":
    main()
