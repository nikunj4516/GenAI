"""
PART 4 - Task 6: Build the RAG Chain

    User Question -> Retriever -> Context -> Prompt -> LLM -> Answer

The chain (rag.build_rag_chain) injects
  * the retrieved PDF context   (into the system message, {context})
  * the conversation history          (into the MessagesPlaceholder, {chat_history})

Part 1  a factual question
Part 2  a question that is not in the PDF  -> "I don't know"
Part 3  a follow-up WITH history, searched with the raw question: shows why conversational RAG needs one more step
        (rewriting the follow-up into a standalone question, done by ConversationalRAG in Task 7)

Needs:  an LLM and embeddings (OpenAI key or Ollama), see .env.example
Run:    python PART4_Conversational_RAG_Chain/task6_build_rag_chain.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.messages import AIMessage, HumanMessage

import ingestion
import models
from rag import ConversationalRAG, build_rag_chain, is_not_found


def main():
    print("=" * 70)
    print("TASK 6: BUILD THE RAG CHAIN")
    print("=" * 70)
    try:
        llm = models.get_llm()
        retriever = ingestion.get_retriever()
    except models.ModelNotConfigured as error:
        models.fail(f"No LLM / embedding model available.\n{error}")
    except Exception as error:
        models.fail_llm(error)

    chain = build_rag_chain(llm, retriever)
    print(f"\nLLM: {models.provider_label()}   |   retriever: FAISS similarity search, k={config.RETRIEVER_K}")
    print("Chain: question -> retriever -> context (+ chat_history) -> RAG_PROMPT -> LLM -> answer")

    try:
        print("\n--- Part 1: a factual question (no history yet) ---")
        question = config.RETRIEVAL_QUERIES[0][0]
        out = chain.invoke({"question": question, "chat_history": []})
        print(f"Q: {question}\nA: {out['answer'].strip()}")
        print(f"Retrieved chunks: {ingestion.source_labels(out['docs'])}")
        first_answer = out["answer"].strip()

        print("\n--- Part 2: a question that is not in the PDF ---")
        question = config.UNKNOWN_QUESTIONS[0]
        out = chain.invoke({"question": question, "chat_history": []})
        print(f"Q: {question}\nA: {out['answer'].strip()}")
        print(f"Grounded (said it does not know): {is_not_found(out['answer'])}")

        print("\n--- Part 3: a follow-up question with history ---")
        history = [HumanMessage(content=config.RETRIEVAL_QUERIES[0][0]), AIMessage(content=first_answer)]
        follow_up = "What is its runtime?"
        out = chain.invoke({"question": follow_up, "chat_history": history})
        print(f"History injected: {len(history)} messages (the first question and its answer)")
        print(f"Q: {follow_up}\nA: {out['answer'].strip()}")
        raw = ingestion.source_labels(out["docs"])
        print(f"Chunks found by searching with the raw follow-up '{follow_up}':\n   {raw}")
        has_avatar = any("Avatar" in label for label in raw)
        print(f"   Avatar among them: {has_avatar}  -> the words 'its runtime' say nothing about WHICH movie")

        bot = ConversationalRAG(llm, retriever)
        bot.history.replace(history)
        turn = bot.ask(follow_up)
        print(f"\nWith the standalone-question step (ConversationalRAG, Task 7):")
        print(f"   follow-up rewritten as: {turn.standalone!r}")
        print(f"   chunks found: {turn.sources}")
        print(f"   A: {turn.answer}")
    except Exception as error:
        models.fail_llm(error)

    print("\nSUMMARY: the plain chain answers questions that carry their own keywords and says 'I don't know' otherwise.")
    print("A follow-up needs its question rewritten with the chat history before retrieval; that is Task 7.")


if __name__ == "__main__":
    main()
