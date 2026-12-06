"""
Task 5 - Prompt engineering for CodeLlama.

  1. One prompt template per task type (prompts.py): a SYSTEM message with the role, the rules and the exact answer format,
     and a HUMAN message with the user's request or code.
  2. Outputs must be clear, structured and readable. Here that is MEASURED for every task type, with a plain prompt and with
     the template: are all required headings present? is there a ```python block? is the answer cut off? does the code parse?

Run:  python PART2_CodeLlama_Application/task5_prompt_engineering.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import assistant
import models
import prompts
import samples


def plain_prompt(task):
    """What a user would type without a template."""
    sample = samples.SAMPLES[task]
    if task == "Generate Code":
        return sample["text"]
    if task == "Explain Code":
        return f"Explain this code:\n{sample['text']}"
    if task == "Debug Code":
        return f"Fix this code:\n{sample['text']}\n{sample['error']}"
    return f"Optimize this code:\n{sample['text']}"


def main():
    print("=" * 70 + "\nPart A - the prompt templates (what is sent to the model)\n" + "=" * 70)
    first = prompts.build_prompt(prompts.TASKS[0]).format_messages(**assistant._variables(prompts.TASKS[0], samples.PRIME_PROMPT, ""))
    shared = first[0].content.split("\n\nTask: ")[0]
    print("\nThe SYSTEM message starts the same way for every task type (role + rules):\n")
    print("  " + shared.replace("\n", "\n  "))
    for task in prompts.TASKS:
        template = prompts.build_prompt(task)
        print("\n" + "-" * 70 + f"\n{task}   variables: {sorted(template.input_variables)}\n" + "-" * 70)
        sample = samples.SAMPLES[task]
        values = assistant._variables(task, sample["text"], sample["error"])
        system, human = template.format_messages(**values)
        print("[system] ... then the task-specific part:\n  " + ("Task: " + system.content.split("\n\nTask: ", 1)[1]).replace("\n", "\n  "))
        print("[human]\n  " + human.content.replace("\n", "\n  "))

    print("\n" + "=" * 70 + "\nPart B - does the output follow the format?  (plain prompt vs template, one answer each, no retry)\n" + "=" * 70)
    try:
        llm = models.get_chat_model()
    except models.ModelNotConfigured as error:
        models.fail(str(error))

    rows = []
    for task in prompts.TASKS:
        sample = samples.SAMPLES[task]
        try:
            started = time.time()
            plain = models.answer_text(llm.invoke(plain_prompt(task)))
            plain_time = time.time() - started
            templated = assistant.run_task(task, sample["text"], sample["error"], llm=llm, retries=0)
        except Exception as error:      # noqa: BLE001
            print(models.explain_error(error))
            break
        plain_problems = assistant.find_problems(plain, task)
        rows.append((task, plain_problems, templated.problems, plain_time, templated.seconds))
        print(f"\n--- {task} ---")
        print(f"  plain prompt   : {len(plain.split()):>4} words, problems: {'; '.join(plain_problems) or 'none'}")
        print(f"  template       : {len(templated.answer.split()):>4} words, problems: {'; '.join(templated.problems) or 'none'}")
        print("  template answer (start):\n    " + "\n    ".join(templated.answer.splitlines()[:8]))

    if rows:
        print("\n" + "=" * 70 + "\nSUMMARY (number of problems found in one answer; 0 = follows the format)\n" + "=" * 70)
        print(f"{'task':<16}{'plain prompt':>14}{'template':>10}")
        for task, plain_problems, template_problems, _, _ in rows:
            print(f"{task:<16}{len(plain_problems):>14}{len(template_problems):>10}")
        print("\nThe plain prompt never asks for the headings, so missing them is expected - the column shows what you get without a template.")
        print("The check only looks at the STRUCTURE (headings, code block, cut-off, syntax). It does not judge whether the "
              "advice is right - read the answers and run the code yourself.")


if __name__ == "__main__":
    main()
