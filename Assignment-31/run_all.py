"""
run_all.py - runs Tasks 1-9 in order (Task 10 is the chatbot application, Task 11 is the written file).

A task that cannot run (no OpenAI key, Ollama not running) prints why and the next task continues.
Chatbot (Task 10):  python PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py [--interactive]
                    streamlit run PART6_Mini_Project_PDF_Chatbot/task10_streamlit_app.py

Run:  python run_all.py
"""

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TASKS = [
    ("Task 1", "PART1_PDF_Ingestion/task1_load_pdf_documents.py"),
    ("Task 2", "PART1_PDF_Ingestion/task2_split_documents.py"),
    ("Task 3", "PART2_Embeddings_Vector_Store/task3_create_embeddings.py"),
    ("Task 4", "PART2_Embeddings_Vector_Store/task4_vectorstore_retriever.py"),
    ("Task 5", "PART3_Conversational_Prompt/task5_rag_prompt_template.py"),
    ("Task 6", "PART4_Conversational_RAG_Chain/task6_build_rag_chain.py"),
    ("Task 7", "PART4_Conversational_RAG_Chain/task7_maintain_message_history.py"),
    ("Task 8", "PART4_Conversational_RAG_Chain/task8_trimming_chat_history.py"),
    ("Task 9", "PART5_Multi_Turn_Testing/task9_followup_qa_testing.py"),
    ("Task 10", "PART6_Mini_Project_PDF_Chatbot/task10_pdf_chatbot.py"),
]


def main():
    status = {}
    for name, path in TASKS:
        print("\n" + "#" * 70 + f"\n# {name}: {path}\n" + "#" * 70)
        sys.argv = [path]                                   # Task 10 runs its scripted demo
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
    print("  Task 10 (Streamlit UI)  streamlit run PART6_Mini_Project_PDF_Chatbot/task10_streamlit_app.py")
    print("  Task 11 read PART6_Mini_Project_PDF_Chatbot/task11_observations_insights.md")


if __name__ == "__main__":
    main()
