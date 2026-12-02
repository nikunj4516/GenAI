"""Conversational RAG chain (Tasks 6, 7, 10).

User Question -> (condense with history) -> Retriever -> Context -> Prompt(+history) -> LLM -> Answer
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from app import config
from app.history import ChatSession
from app.llm import get_llm
from app.logger import get_logger
from app.prompts import condense_prompt, format_docs, rag_prompt
from app.vector_store import get_embeddings, get_retriever, load_or_build_vector_store

logger = get_logger(__name__)

MAX_QUESTION_CHARS = 2000


class AssistantError(RuntimeError):
    """Raised when a question cannot be answered (LLM/network failure, empty answer)."""


@dataclass
class RAGResponse:
    answer: str
    sources: list[Document] = field(default_factory=list)
    standalone_question: str = ""
    latency_seconds: float = 0.0


def build_rag_chain(retriever: BaseRetriever, llm: BaseChatModel, condense: bool | None = None) -> Runnable:
    """Task 6: build the chain.

    Input : {"question": str, "chat_history": list[BaseMessage]}
    Output: dict with question, chat_history, standalone_question, docs, context, answer
    """
    condense = config.CONDENSE_QUESTIONS if condense is None else condense
    condense_chain = condense_prompt | llm | StrOutputParser()

    def make_standalone(inputs: dict) -> str:
        question, history = inputs["question"], inputs["chat_history"]
        if not condense or not history:
            return question  # first turn: nothing to resolve
        rewritten = condense_chain.invoke({"question": question, "chat_history": history})
        rewritten = rewritten.strip().strip('"').strip()
        # Guard against a model that answers instead of rewriting.
        return rewritten if rewritten and len(rewritten) <= 500 else question

    retrieval = (
        RunnablePassthrough.assign(standalone_question=RunnableLambda(make_standalone))
        | RunnablePassthrough.assign(
            docs=RunnableLambda(lambda x: retriever.invoke(x["standalone_question"]))
        )
        | RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_docs(x["docs"])))
    )
    answer_chain = rag_prompt | llm | StrOutputParser()
    return retrieval | RunnablePassthrough.assign(answer=answer_chain)


class ConversationalRAG:
    """Retrieval + message history: asks questions and remembers the conversation."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
        session: ChatSession | None = None,
        condense: bool | None = None,
    ) -> None:
        self.session = session if session is not None else ChatSession()
        self._chain = build_rag_chain(retriever, llm, condense)

    def ask(self, question: str) -> RAGResponse:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must be a non-empty string")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question is too long (max {MAX_QUESTION_CHARS} characters)")

        history = self.session.get_history()
        started = time.perf_counter()
        try:
            result = self._chain.invoke({"question": question, "chat_history": history})
        except Exception as exc:
            logger.exception("Chain failed for question %r", question[:100])
            raise AssistantError(f"The assistant could not answer ({type(exc).__name__}): {exc}") from exc

        answer = (result.get("answer") or "").strip()
        if not answer:
            raise AssistantError("The model returned an empty answer. Try increasing LLM_MAX_TOKENS.")

        self.session.add_turn(question, answer)  # Task 7: store user + AI messages
        elapsed = time.perf_counter() - started
        logger.info("Answered in %.2fs | history=%d messages", elapsed, len(self.session))
        return RAGResponse(
            answer=answer,
            sources=result.get("docs", []),
            standalone_question=result.get("standalone_question", question),
            latency_seconds=elapsed,
        )

    def reset(self) -> None:
        self.session.clear()


def build_components(force_rebuild: bool = False):
    """Build the shared, expensive parts once: (retriever, llm, vector_store)."""
    embeddings = get_embeddings()
    store = load_or_build_vector_store(embeddings, force_rebuild=force_rebuild)
    return get_retriever(store), get_llm(), store


def create_assistant(session: ChatSession | None = None, force_rebuild: bool = False) -> ConversationalRAG:
    retriever, llm, _ = build_components(force_rebuild=force_rebuild)
    return ConversationalRAG(retriever, llm, session=session)
