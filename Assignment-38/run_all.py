"""
run_all.py - runs Tasks 1, 2, 3 and 5 in order (Task 4 is the Streamlit app, started separately).

A task that cannot run (Ollama not running, model not pulled) prints why, and the next task continues.
The Streamlit app:  streamlit run PART2_CodeLlama_Application/task4_streamlit_code_assistant.py

Run:  python run_all.py
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TASKS = [
    ("Task 1", "PART1_CodeLlama_Ollama/task1_setup_codellama.py"),
    ("Task 2", "PART1_CodeLlama_Ollama/task2_basic_interaction.py"),
    ("Task 3", "PART1_CodeLlama_Ollama/task3_code_assistant_features.py"),
    ("Task 5", "PART2_CodeLlama_Application/task5_prompt_engineering.py"),
]


def main():
    sys.argv = sys.argv[:1]                     # a task must not see the arguments of run_all.py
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
    print("  Task 4  run the app yourself: streamlit run PART2_CodeLlama_Application/task4_streamlit_code_assistant.py")
    print("  Notes   PART2_CodeLlama_Application/task5_prompt_design_notes.md")


if __name__ == "__main__":
    main()
