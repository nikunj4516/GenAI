"""
run_all.py - runs Tasks 1-8 in order (Task 9 is the written file PART4_Observations_Insights/task9_conceptual_answers.md).

A task that cannot run (no OpenAI key, Ollama not running) prints why and the next task continues.
The Streamlit app is started separately:  streamlit run PART3_Unified_QA_App/task8_streamlit_app.py
The CLI chat is started separately:        python PART3_Unified_QA_App/task8_chatbot_cli.py

Run:  python run_all.py
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TASKS = [
    ("Task 1", "PART1_OpenAI_QA_Chatbot/task1_openai_setup.py"),
    ("Task 2", "PART1_OpenAI_QA_Chatbot/task2_basic_openai_qa.py"),
    ("Task 3", "PART1_OpenAI_QA_Chatbot/task3_multi_turn_openai.py"),
    ("Task 4", "PART2_Ollama_QA_Chatbot/task4_ollama_setup.py"),
    ("Task 5", "PART2_Ollama_QA_Chatbot/task5_ollama_chat_model.py"),
    ("Task 6", "PART2_Ollama_QA_Chatbot/task6_compare_openai_vs_ollama.py"),
    ("Task 7", "PART3_Unified_QA_App/task7_model_switch.py"),
]


def main():
    status = {}
    for name, path in TASKS:
        print("\n" + "#" * 70 + f"\n# {name}: {path}\n" + "#" * 70)
        try:
            runpy.run_path(os.path.join(ROOT, path), run_name="__main__")
            status[name] = "done"
        except SystemExit as stop:
            status[name] = "done" if stop.code in (None, 0) else "skipped (see message above)"
        except Exception as error:
            status[name] = f"ERROR: {type(error).__name__}: {error}"
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    for name, result in status.items():
        print(f"  {name:<8}{result}")
    print("  Task 8  run the app yourself: python PART3_Unified_QA_App/task8_chatbot_cli.py   or   streamlit run PART3_Unified_QA_App/task8_streamlit_app.py")
    print("  Task 9  read PART4_Observations_Insights/task9_conceptual_answers.md")


if __name__ == "__main__":
    main()
