"""ChatGroq RAG chain (Task 6) with history, streaming and timings (Tasks 8-10).

User Question -> (condense with history) -> Retriever -> Context -> Prompt(+history) -> ChatGroq -> Answer
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from app import config
from app.history import ChatSession
from app.logger import get_logger
from app.prompts import condense_prompt, format_docs, rag_prompt

logger = get_logger(__name__)

MAX_QUESTION_CHARS = 2000


class AssistantError(RuntimeError):
    """Raised when a question cannot be answered (LLM/network failure, empty answer)."""


@dataclass
class RAGResponse:
    answer: str
    sources: list[Document] = field(default_factory=list)
    standalone_question: str = ""
    search_seconds: float = 0.0       # query rewrite + vector search
    first_token_seconds: float = 0.0  # from the request until the first answer text
    latency_seconds: float = 0.0      # total


def build_chain_parts(
    retriever: BaseRetriever, llm: BaseChatModel, condense: bool | None = None
) -> tuple[Runnable, Runnable]:
    """Return (retrieval_chain, answer_chain).

    retrieval_chain: {"question", "chat_history"} -> same dict + standalone_question, docs, context
    answer_chain   : that dict -> answer text (streamable)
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

    retrieval_chain = (
        RunnablePassthrough.assign(standalone_question=RunnableLambda(make_standalone))
        | RunnablePassthrough.assign(docs=RunnableLambda(lambda x: retriever.invoke(x["standalone_question"])))
        | RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_docs(x["docs"])))
    )
    answer_chain = rag_prompt | llm | StrOutputParser()
    return retrieval_chain, answer_chain


def build_rag_chain(retriever: BaseRetriever, llm: BaseChatModel, condense: bool | None = None) -> Runnable:
    """Task 6: the full chain  Question -> Retriever -> Context -> Prompt -> ChatGroq -> Answer.

    Input : {"question": str, "chat_history": list[BaseMessage]}  (use [] for no history)
    Output: dict with question, chat_history, standalone_question, docs, context, answer
    """
    retrieval_chain, answer_chain = build_chain_parts(retriever, llm, condense)
    return retrieval_chain | RunnablePassthrough.assign(answer=answer_chain)


class RAGStream:
    """One streamed answer. Iterate `chunks()` to get text as it is generated.

    After the iteration finishes, `answer`, `sources`, `standalone_question` and the
    timing fields are filled in, and the turn has been stored in the chat history.
    """

    def __init__(self, bot: "ConversationalRAG", question: str, history: list) -> None:
        self._bot = bot
        self._question = question
        self._history = history
        self.answer = ""
        self.sources: list[Document] = []
        self.standalone_question = question
        self.search_seconds = 0.0
        self.first_token_seconds = 0.0
        self.total_seconds = 0.0

    def chunks(self) -> Iterator[str]:
        started = time.perf_counter()
        try:
            prepared = self._bot._retrieval_chain.invoke(
                {"question": self._question, "chat_history": self._history}
            )
        except Exception as exc:
            logger.exception("Retrieval failed for question %r", self._question[:100])
            raise AssistantError(f"Could not search the documents ({type(exc).__name__}): {exc}") from exc
        self.sources = prepared.get("docs", [])
        self.standalone_question = prepared.get("standalone_question", self._question)
        self.search_seconds = time.perf_counter() - started

        parts: list[str] = []
        try:
            for piece in self._bot._answer_chain.stream(prepared):
                if not piece:
                    continue
                if not parts:
                    self.first_token_seconds = time.perf_counter() - started
                parts.append(piece)
                yield piece
        except Exception as exc:
            logger.exception("Answer generation failed for question %r", self._question[:100])
            raise AssistantError(f"The model could not answer ({type(exc).__name__}): {exc}") from exc

        self.answer = "".join(parts).strip()
        self.total_seconds = time.perf_counter() - started
        if not self.answer:
            raise AssistantError("The model returned an empty answer. Try increasing LLM_MAX_TOKENS.")

        self._bot.session.add_turn(self._question, self.answer)  # store user + AI messages
        logger.info(
            "Answered | search=%.2fs first_token=%.2fs total=%.2fs | history=%d messages",
            self.search_seconds, self.first_token_seconds, self.total_seconds, len(self._bot.session),
        )

    def __iter__(self) -> Iterator[str]:
        return self.chunks()

    def result(self) -> RAGResponse:
        return RAGResponse(
            answer=self.answer,
            sources=self.sources,
            standalone_question=self.standalone_question,
            search_seconds=self.search_seconds,
            first_token_seconds=self.first_token_seconds,
            latency_seconds=self.total_seconds,
        )


class ConversationalRAG:
    """Retrieval + ChatGroq + message history."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
        session: ChatSession | None = None,
        condense: bool | None = None,
    ) -> None:
        self.session = session if session is not None else ChatSession()  # (an empty session is falsy!)
        self._retrieval_chain, self._answer_chain = build_chain_parts(retriever, llm, condense)

    @staticmethod
    def _validate(question: str) -> str:
        question = (question or "").strip()
        if not question:
            raise ValueError("Please type a question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"The question is too long (max {MAX_QUESTION_CHARS} characters).")
        return question

    def ask_stream(self, question: str) -> RAGStream:
        """Streaming answer (used by the Streamlit UI through st.write_stream)."""
        question = self._validate(question)
        return RAGStream(self, question, self.session.get_history())

    def ask(self, question: str) -> RAGResponse:
        """Blocking answer (used by the command-line tasks and tests)."""
        stream = self.ask_stream(question)
        for _ in stream.chunks():
            pass
        return stream.result()

    def reset(self) -> None:
        self.session.clear()
