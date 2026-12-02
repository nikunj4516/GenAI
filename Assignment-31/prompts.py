"""
prompts.py - the prompts of the conversational RAG chatbot.

    RAG_PROMPT       Task 5: system message (RAG rules + {context}) | MessagesPlaceholder("chat_history") | human {question}
    CONDENSE_PROMPT  rewrites a follow-up ("Explain more") into a standalone question before retrieval
    JUDGE_PROMPT     checks that an answer is supported by the retrieved context (used by the tests)
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config

RAG_SYSTEM = (
    "You are a PDF Q&A assistant for a collection of movie guide PDFs.\n"
    "Rules:\n"
    "1. Answer ONLY from the PDF context below. Never use outside knowledge, even if you know the answer.\n"
    f"2. If the PDF context does not contain the answer, reply exactly: {config.NOT_FOUND_ANSWER}\n"
    "3. Use the chat history only to understand what the user refers to in follow-up questions "
    "(for example 'it', 'explain more', 'the previous point'). Facts must still come from the context.\n"
    "4. Be concise: two to four sentences, and name the movie you are talking about.\n\n"
    "Context:\n{context}"
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM),                                   # 1. system message (RAG instructions)
        MessagesPlaceholder("chat_history", optional=True),       # 2. the conversation so far
        ("human", "{question}"),                                  # 3. the current question
    ]
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and the latest user question, rewrite the latest question as a standalone question "
            "that can be understood without the chat history. Replace pronouns and vague phrases ('it', 'that movie', "
            "'explain more', 'the previous point', 'the first movie') with the exact names from the history. "
            "Do NOT answer the question. If it is already a standalone question, return it unchanged. "
            "Return only the question.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check whether an answer is supported by the context. Reply with exactly one word: "
            "YES if every fact in the answer is stated in the context, NO if any part of the answer is not in the context.",
        ),
        ("human", "Context:\n{context}\n\nAnswer to check:\n{answer}"),
    ]
)
