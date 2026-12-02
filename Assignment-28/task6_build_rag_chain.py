"""Task 6: Build the RAG Chain.

    User Question -> Retriever -> Context -> Prompt -> LLM -> Answer

with retrieved context AND conversation history injected into the prompt.
Part A walks through every step manually; Part B runs the same thing as one LCEL chain.

Run:  python "PART 4 — Q&A RAG Chain with Message History/task6_build_rag_chain.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402

from app import config  # noqa: E402
from app.document_loader import DocumentLoadError  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402
from app.prompts import format_docs, rag_prompt  # noqa: E402
from app.rag_chain import build_components, build_rag_chain  # noqa: E402
from app.vector_store import VectorStoreError  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 6: Build the RAG Chain")
    print("=" * 70)
    try:
        retriever, llm, _ = build_components()
    except (LLMConfigError, VectorStoreError, DocumentLoadError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"LLM: {config.GROQ_MODEL} | retriever k={config.TOP_K}")

    question = "What is chunk overlap and why is it useful?"
    history = [
        HumanMessage(content="What is chunking?"),
        AIMessage(content="Chunking splits long documents into smaller pieces."),
    ]

    print("\n" + "=" * 70)
    print("PART A - step by step")
    print("=" * 70)
    print(f"1. User question : {question}")
    docs = retriever.invoke(question)
    print(f"2. Retriever     : {len(docs)} chunks -> {[d.metadata['source'] for d in docs]}")
    context = format_docs(docs)
    print(f"3. Context       : {len(context)} characters injected into the system message")
    prompt_value = rag_prompt.invoke({"context": context, "chat_history": history, "question": question})
    print(f"4. Prompt        : {len(prompt_value.to_messages())} messages "
          f"(system + {len(history)} history + human)")
    answer = (llm | StrOutputParser()).invoke(prompt_value)
    print(f"5. LLM answer    :\n{answer}")

    print("\n" + "=" * 70)
    print("PART B - the same flow as a single LCEL chain")
    print("=" * 70)
    chain = build_rag_chain(retriever, llm)
    tests = [
        ("In-document question", "What does FAISS stand for and who created it?"),
        ("NOT in the documents", "What is the capital of France?"),
    ]
    for label, q in tests:
        result = chain.invoke({"question": q, "chat_history": []})
        print(f"\n[{label}] {q}")
        print(f"Sources: {sorted({d.metadata['source'] for d in result['docs']})}")
        print(f"Answer : {result['answer']}")

    print("\n[OK] Task 6 finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
