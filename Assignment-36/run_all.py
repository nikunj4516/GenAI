"""
run_all.py - runs Tasks 1-10 in order.

A task that cannot run (no internet for the first model download, no HF_TOKEN for the remote parts) prints why, and the
next task continues. The first run downloads the two local models (about 1 GB + 1 GB); later runs use the cache.

Run:  python run_all.py
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TASKS = [
    ("Task 1", "PART1_HuggingFace_Basics/task1_load_huggingface_model.py"),
    ("Task 2", "PART1_HuggingFace_Basics/task2_generate_simple_prompt.py"),
    ("Task 3", "PART1_HuggingFace_Basics/task3_observe_output_quality.py"),
    ("Task 4", "PART2_LangChain_Integration/task4_langchain_huggingface_wrappers.py"),
    ("Task 5", "PART2_LangChain_Integration/task5_replace_openai_with_huggingface.py"),
    ("Task 6", "PART2_LangChain_Integration/task6_test_multiple_prompts.py"),
    ("Task 7", "PART3_Chat_Prompt_Template/task7_create_chat_prompt_template.py"),
    ("Task 8", "PART3_Chat_Prompt_Template/task8_system_and_human_messages.py"),
    ("Task 9", "PART3_Chat_Prompt_Template/task9_generate_with_chat_template.py"),
    ("Task 10", "PART3_Chat_Prompt_Template/task10_compare_chat_vs_normal_prompt.py"),
]


def main():
    status = {}
    for name, path in TASKS:
        print("\n" + "#" * 70 + f"\n# {name}: {path}\n" + "#" * 70)
        try:
            runpy.run_path(os.path.join(ROOT, path), run_name="__main__")
            status[name] = "done"
        except SystemExit as stop:
            status[name] = "done" if stop.code in (None, 0) else "stopped (see message above)"
        except Exception as error:
            status[name] = f"ERROR: {type(error).__name__}: {error}"
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    for name, result in status.items():
        print(f"  {name:<8}{result}")
    print("  Notes   PART1_HuggingFace_Basics/task3_observation_notes.md, PART3_Chat_Prompt_Template/task10_comparison_notes.md")


if __name__ == "__main__":
    main()
