"""
history.py - storing and trimming the conversation history (Tasks 3 and 4).

    ChatHistory                      a list of messages with add_user() / add_ai()
    count_tokens(messages)           approximate number of tokens (about 4 characters = 1 token)
    trim_by_count(messages, n)       keep only the last n messages
    trim_by_tokens(messages, max)    drop the oldest messages until the history fits the token budget
    trim_history(messages, ...)      both limits together (what the chatbot uses)
    trim_with_langchain(...)         the same trimming with LangChain's own trim_messages (for comparison)

Rules every trim function follows:
  * the newest messages are kept, the oldest are dropped;
  * a SystemMessage at the start is always kept;
  * the history never starts with an orphaned AI reply: if the cut would leave an AIMessage first, it is dropped too,
    so the model always sees complete question/answer pairs.
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages


def count_tokens(messages):
    """Approximate token count of a list of messages."""
    return count_tokens_approximately(messages) if messages else 0


class ChatHistory:
    """The conversation as a plain list of messages."""

    def __init__(self, messages=None):
        self._messages = list(messages or [])

    def add_user(self, text):
        self._messages.append(HumanMessage(content=text))

    def add_ai(self, text):
        self._messages.append(AIMessage(content=text))

    @property
    def messages(self):
        return list(self._messages)          # a copy: callers cannot change the history by accident

    def replace(self, messages):
        self._messages = list(messages)

    def clear(self):
        self._messages = []

    def __len__(self):
        return len(self._messages)


def _split_system(messages):
    """(leading system messages, the rest)."""
    i = 0
    while i < len(messages) and isinstance(messages[i], SystemMessage):
        i += 1
    return list(messages[:i]), list(messages[i:])


def _start_on_human(chat):
    """Drop messages from the front until the first one is a HumanMessage."""
    while chat and not isinstance(chat[0], HumanMessage):
        chat = chat[1:]
    return chat


def trim_by_count(messages, max_messages):
    """Keep at most `max_messages` of the newest chat messages (system messages are not counted)."""
    system, chat = _split_system(messages)
    if max_messages is not None and max_messages >= 0:
        chat = chat[-max_messages:] if max_messages else []
    return system + _start_on_human(chat)


def trim_by_tokens(messages, max_tokens):
    """Drop the oldest chat messages until the whole list fits into `max_tokens` (approximate tokens)."""
    system, chat = _split_system(messages)
    if max_tokens is not None:
        while chat and count_tokens(system + chat) > max_tokens:
            chat = chat[1:]
    return system + _start_on_human(chat)


def trim_history(messages, max_messages=None, max_tokens=None):
    """Apply the message limit and the token limit (either one can be None)."""
    return trim_by_tokens(trim_by_count(messages, max_messages), max_tokens)


def trim_with_langchain(messages, max_tokens):
    """The same idea with LangChain's built-in helper (keeps the newest messages, starts on a human message)."""
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",
        token_counter=count_tokens_approximately,
        include_system=True,
        start_on="human",
        allow_partial=False,
    )


def describe(messages, width=60):
    """One line per message, for printing."""
    lines = []
    for m in messages:
        kind = {"system": "System", "human": "Human", "ai": "AI"}.get(m.type, m.type)
        text = " ".join(str(m.content).split())
        lines.append(f"{kind:<6}| {text[:width]}{'...' if len(text) > width else ''}")
    return lines
