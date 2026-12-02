"""Task 6: Build the RAG Chain.

    User Question -> Retriever -> Context -> Prompt -> ChatGroq -> Answer

Part A walks through each step; Part B runs the finished LCEL chain on multiple questions.

Run:  python "PART 3 — ChatGroq RAG Chain/task6_build_rag_chain.py"
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.output_parsers import StrOutputParser  # noqa: E402

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError, load_documents  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402
from app.prompts import format_docs, rag_prompt  # noqa: E402
from app.rag_chain import build_rag_chain  # noqa: E402
from app.vector_store import VectorStoreError, build_knowledge_base, get_embeddings  # noqa: E402

QUESTIONS = [
    "What is the LPU and why is it fast?",
    "What do the chunk_size and chunk_overlap settings control?",
    "Which Streamlit function shows streaming text?",
    "What should a chatbot do when the answer is not in the documents?",
    "What is the capital of France?",  # not in the documents -> must say "I don't know"
]


def main() -> int:
    print("=" * 70)
    print("TASK 6: Build the RAG Chain")
    print("=" * 70)
    try:
        llm = get_llm()
        kb = build_knowledge_base(load_documents(), get_embeddings())
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    retriever = kb.make_retriever()
    print(f"Knowledge base: {kb.num_documents} documents -> {kb.num_chunks} chunks | model: {config.GROQ_MODEL}")

    print("\n" + "=" * 70)
    print("PART A - the five steps, one at a time")
    print("=" * 70)
    question = QUESTIONS[0]
    print(f"1. User question: {question}")
    docs = retriever.invoke(question)
    print(f"2. Retriever    : {len(docs)} chunks from {sorted({d.metadata['source'] for d in docs})}")
    context = format_docs(docs)
    print(f"3. Context      : {len(context)} characters")
    prompt_value = rag_prompt.invoke({"context": context, "question": question, "chat_history": []})
    print(f"4. Prompt       : {len(prompt_value.to_messages())} messages (system with context + human question)")
    print(f"5. ChatGroq     : {(llm | StrOutputParser()).invoke(prompt_value)}")

    print("\n" + "=" * 70)
    print("PART B - the same flow as one LCEL chain, multiple questions")
    print("=" * 70)
    chain = build_rag_chain(retriever, llm)
    failures = 0
    for number, q in enumerate(QUESTIONS, start=1):
        started = time.perf_counter()
        try:
            result = chain.invoke({"question": q, "chat_history": []})
        except Exception as exc:
            failures += 1
            print(f"\nQ{number}: {q}\n[ERROR] {type(exc).__name__}: {exc}")
            continue
        print(f"\nQ{number}: {q}")
        print(f"Sources: {sorted({d.metadata['source'] for d in result['docs']})} | {time.perf_counter() - started:.2f}s")
        print(f"Answer : {result['answer']}")

    print("\n[OK] Task 6 finished." if not failures else f"\n[WARN] {failures} question(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
