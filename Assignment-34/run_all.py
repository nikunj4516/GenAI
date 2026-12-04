"""
run_all.py - runs the code tasks in order (the written answers are .md files in the PART folders).

A task that cannot run (no LLM key, Ollama not running) prints why, and the next task continues.

Run:  python run_all.py
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TASKS = [
    ("Task 1", "PART1_Basic_Summarization/task1_load_prepare_text.py"),
    ("Task 2", "PART1_Basic_Summarization/task2_prompt_based_summary.py"),
    ("Task 3", "PART1_Basic_Summarization/task3_prompt_variations.py"),
    ("Task 5", "PART2_Stuff_Chain/task5_stuff_summarization_chain.py"),
    ("Task 6", "PART2_Stuff_Chain/task6_compare_prompt_vs_stuff.py"),
    ("Task 8", "PART3_Map_Reduce_Chain/task8_map_reduce_chain.py"),
    ("Task 9", "PART3_Map_Reduce_Chain/task9_analyze_map_outputs.py"),
    ("Task 11", "PART4_Refine_Chain/task11_refine_chain.py"),
    ("Task 12", "PART4_Refine_Chain/task12_compare_all_methods.py"),
    ("Task 13", "PART5_Mini_Project/task13_document_summarizer.py"),
]
WRITTEN = [
    ("Task 4", "PART2_Stuff_Chain/task4_why_stuff_chain.md"),
    ("Task 7", "PART3_Map_Reduce_Chain/task7_why_map_reduce.md"),
    ("Task 10", "PART4_Refine_Chain/task10_understanding_refine.md"),
    ("Task 14", "PART5_Mini_Project/task14_observations_insights.md"),
]


def main():
    status = {}
    for name, path in TASKS:
        print("\n" + "#" * 70 + f"\n# {name}: {path}\n" + "#" * 70)
        sys.argv = [path]
        try:
            runpy.run_path(os.path.join(ROOT, path), run_name="__main__")
            status[name] = "done"
        except SystemExit as stop:
            status[name] = "done" if stop.code in (None, 0) else "skipped (see message above)"
        except Exception as error:
            status[name] = f"ERROR: {type(error).__name__}: {error}"
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    for name, result in status.items():
        print(f"  {name:<9}{result}")
    print("  Written answers (conceptual tasks) are in these files:")
    for name, path in WRITTEN:
        print(f"    {name:<9}{path}")


if __name__ == "__main__":
    main()
