"""
rag.py - the RAG chains and the conversational RAG chatbot (Tasks 6-10).

    build_rag_chain(llm, retriever)       Task 6: question -> retriever -> context -> prompt -> LLM -> answer
    ConversationalRAG(llm, retriever)     Tasks 7-10: the same chain + message history + question rewriting + trimming
    is_not_found(answer)                  True when the answer is the "I don't know" answer

Why conversational RAG needs one more step
------------------------------------------
A normal RAG chain searches the vector store with the user's question. A follow-up such as "What is its runtime?"
or "Explain more" has no useful words to search for, so the retriever returns the wrong chunks. The chatbot therefore
first rewrites the follow-up into a STANDALONE question using the chat history ("What is the runtime of Avatar?"),
searches with that, and then answers with the retrieved context AND the chat history:

    history + question -> [rewrite] -> standalone question -> retriever -> context
                                                                              |
    history (MessagesPlaceholder) + question + context -> prompt -> LLM -> answer -> history (append, trim)
"""

from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

import config
import ingestion
from history import ChatHistory, count_tokens, trim_history
from prompts import CONDENSE_PROMPT, JUDGE_PROMPT, RAG_PROMPT


def is_not_found(answer):
    """True when the answer says that the documents do not contain the information."""
    text = answer.lower().replace("’", "'")
    return "i don't know" in text or "i do not know" in text


# ------------------------------------------------------------------ Task 6: the plain RAG chain
def build_rag_chain(llm, retriever):
    """question (+ optional chat_history) -> retriever -> context -> prompt -> LLM -> {answer, sources, docs}."""
    return (
        RunnablePassthrough.assign(docs=lambda x: retriever.invoke(x["question"]))
        .assign(context=lambda x: ingestion.format_docs(x["docs"]))
        | RunnableParallel(
            answer=RAG_PROMPT | llm | StrOutputParser(),
            sources=lambda x: ingestion.source_labels(x["docs"]),
            docs=lambda x: x["docs"],
        )
    )


# ------------------------------------------------------------------ Tasks 7-10: conversational RAG
@dataclass
class RagTurn:
    question: str
    standalone: str                 # the question that was used for retrieval
    answer: str
    found: bool                     # False when the bot said "I don't know"
    sources: list
    docs: list = field(repr=False)
    sent_history: int = 0           # past messages sent to the model with this question
    dropped: int = 0                # old messages trimmed away because of this turn
    history_size: int = 0           # messages remembered afterwards


class ConversationalRAG:
    def __init__(self, llm, retriever, max_messages=config.MAX_HISTORY_MESSAGES,
                 max_tokens=config.MAX_HISTORY_TOKENS, rewrite=True):
        self.retriever = retriever
        self.rewrite = rewrite                      # False = search with the raw question (to compare)
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self.history = ChatHistory()                # what the model sees (trimmed)
        self.log = []                               # full transcript, display only
        self._condense = CONDENSE_PROMPT | llm | StrOutputParser()
        self._answer = RAG_PROMPT | llm | StrOutputParser()
        self.last = None

    # ---- memory (Tasks 7 and 8)
    def reset(self):
        self.history.clear()
        self.log = []
        self.last = None

    def _trim(self):
        before = len(self.history)
        self.history.replace(trim_history(self.history.messages, self.max_messages, self.max_tokens))
        return before - len(self.history)

    def _remember(self, question, answer):
        """Append the user message and the AI message, then trim the oldest messages if a limit is exceeded."""
        self.history.add_user(question)
        self.history.add_ai(answer)
        self.log += [("human", question), ("ai", answer)]
        return self._trim()

    # ---- one question
    def _prepare(self, question):
        pre_dropped = self._trim()                  # a limit that was lowered since the last turn applies at once
        past = self.history.messages
        standalone = question
        if self.rewrite and past:
            standalone = self._condense.invoke({"chat_history": past, "question": question}).strip() or question
        docs = self.retriever.invoke(standalone)
        inputs = {"chat_history": past, "question": question, "context": ingestion.format_docs(docs)}
        return inputs, standalone, docs, pre_dropped

    def _finish(self, question, standalone, answer, docs, past, pre_dropped):
        dropped = pre_dropped + self._remember(question, answer)
        found = not is_not_found(answer)
        self.last = RagTurn(question, standalone, answer, found, ingestion.source_labels(docs) if found else [],
                            docs, len(past), dropped, len(self.history))
        return self.last

    def ask(self, question):
        inputs, standalone, docs, pre_dropped = self._prepare(question)
        answer = self._answer.invoke(inputs).strip()
        return self._finish(question, standalone, answer, docs, inputs["chat_history"], pre_dropped)

    def stream(self, question):
        """Yield the answer piece by piece. When it is finished, `self.last` holds the turn with its sources."""
        inputs, standalone, docs, pre_dropped = self._prepare(question)
        parts = []
        for piece in self._answer.stream(inputs):
            parts.append(piece)
            yield piece
        self._finish(question, standalone, "".join(parts).strip(), docs, inputs["chat_history"], pre_dropped)


def judge_grounded(llm, docs, answer):
    """Ask the LLM whether every fact of the answer is stated in the retrieved chunks (a strong signal, not a proof)."""
    verdict = (JUDGE_PROMPT | llm | StrOutputParser()).invoke(
        {"context": ingestion.format_docs(docs), "answer": answer})
    return verdict.strip().upper().startswith("YES")
