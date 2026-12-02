"""
qa.py - the Q&A chatbot logic shared by all tasks.

    BASIC_PROMPT   ChatPromptTemplate: system message + human message          (Tasks 2 and 5)
    CHAT_PROMPT    the same plus MessagesPlaceholder("chat_history")           (Tasks 3, 7, 8)
    build_chain()  prompt | chat model | StrOutputParser
    get_answer()   the unified function of Task 7:  get_answer(question, model_type="openai")
    Conversation   a chatbot that remembers the last messages and can switch models between questions
"""

import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import models
from history import ChatHistory, trim_history

# Task 2 / 5: the prompt template - a system message (the role) and a human message (the question).
BASIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", config.SYSTEM_PROMPT),
    ("human", "{question}"),
])

# Task 3 / 7 / 8: the same template with a slot for the earlier messages.
CHAT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", config.SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history", optional=True),
    ("human", "{question}"),
])


def build_chain(model_type="openai", prompt=None, llm=None):
    """prompt | chat model | text parser."""
    return (prompt or BASIC_PROMPT) | (llm or models.get_chat_model(model_type)) | StrOutputParser()


def get_answer(question, model_type="openai", history=None):
    """Return the answer of the selected model ("openai" or "ollama").

    `history` is an optional list of earlier HumanMessage / AIMessage objects (a single question needs none).
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("The question is empty.")
    model_type = (model_type or "openai").strip().lower()
    if model_type not in config.MODEL_TYPES:
        raise ValueError(f"model_type must be one of {config.MODEL_TYPES} (got '{model_type}').")
    chain = build_chain(model_type, CHAT_PROMPT)
    return chain.invoke({"question": question, "chat_history": list(history or [])}).strip()


class Conversation:
    """Remembers the conversation and answers with the model chosen for each question."""

    def __init__(self, model_type="openai", max_messages=None):
        self.model_type = model_type
        self.max_messages = config.MAX_HISTORY_MESSAGES if max_messages is None else max_messages
        self.history = ChatHistory()
        self.last_seconds = 0.0

    def ask(self, question, model_type=None):
        """Answer `question` using the memory; store the question and the answer afterwards."""
        if model_type:
            self.model_type = model_type
        past = trim_history(self.history.messages, max_messages=self.max_messages)
        started = time.perf_counter()
        answer = get_answer(question, self.model_type, history=past)
        self.last_seconds = time.perf_counter() - started
        self.history.add_user(question)
        self.history.add_ai(answer)
        self.history.replace(trim_history(self.history.messages, max_messages=self.max_messages))
        return answer

    def reset(self):
        self.history.clear()
