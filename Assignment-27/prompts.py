"""
prompts.py - the chat prompt with a MessagesPlaceholder for the conversation history (Task 2).

    system message      -> the rules of the bot (+ optional {catalog} context)
    MessagesPlaceholder -> the earlier conversation, injected as real Human / AI messages
    human message       -> the new question

The placeholder is filled when the chain is invoked:  chain.invoke({"history": [...], "question": "..."}).
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config


def make_chat_prompt(system_text):
    """system text may contain {catalog}; the history placeholder is optional so a first question works too."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", system_text),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    )


TUTOR_PROMPT = make_chat_prompt(config.TUTOR_SYSTEM)
SUPPORT_PROMPT = make_chat_prompt(config.SUPPORT_SYSTEM)
