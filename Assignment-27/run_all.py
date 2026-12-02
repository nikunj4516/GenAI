"""
run_all.py - runs every code task (1-6) in order.

A task that needs something you do not have (an OpenAI key, a running Ollama) prints a clear message
explaining what to do and the next task still runs.
Task 7 (observations and insights) is the written file PART4_Mini_Project/task7_observations_insights.md.
The optional Streamlit UI is started separately:  streamlit run PART4_Mini_Project/task6_streamlit_app.py

Run:  python run_all.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: F401  (import first: loads .env, hides warnings)

from PART1_Messages_And_Placeholders import task1_chat_messages, task2_messages_placeholder
from PART2_Conversation_History import task3_basic_message_history, task4_trimming_chat_history
from PART3_QA_Chatbot import task5_qa_chatbot
from PART4_Mini_Project import task6_stateful_chatbot

TASKS = [
    ("Task 1", task1_chat_messages),
    ("Task 2", task2_messages_placeholder),
    ("Task 3", task3_basic_message_history),
    ("Task 4", task4_trimming_chat_history),
    ("Task 5", task5_qa_chatbot),
    ("Task 6", task6_stateful_chatbot),
]

if __name__ == "__main__":
    sys.argv = sys.argv[:1]               # tasks must not read run_all's own arguments
    stopped = []
    for name, task in TASKS:
        try:
            task.main()
        except SystemExit as stop:         # a task stops itself when something is missing
            if stop.code not in (0, None):
                stopped.append(name)
        print()

    print("=" * 70)
    if stopped:
        print("These tasks stopped early (no LLM / model error):", ", ".join(stopped))
        print("Read the message printed by each of them for how to fix it.")
    else:
        print("All tasks finished.")
    print("Task 7 answers: PART4_Mini_Project/task7_observations_insights.md")
