"""Message history (Task 7) and trimming (Task 8)."""
from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, trim_messages

from app import config


def approximate_token_count(messages: list[BaseMessage]) -> int:
    """Cheap, dependency-free estimate: ~4 characters per token + 4 tokens of per-message overhead."""
    return sum(len(str(m.content)) // 4 + 4 for m in messages)


def trim_history(
    messages: list[BaseMessage],
    mode: str | None = None,
    max_messages: int | None = None,
    max_tokens: int | None = None,
) -> list[BaseMessage]:
    """Keep only the newest messages that fit the limit; the oldest are dropped first.

    mode="messages" -> limit by number of messages
    mode="tokens"   -> limit by (approximate) token length
    The result always starts with a human message so the history stays well-formed.
    """
    mode = mode or config.HISTORY_TRIM_MODE
    if mode == "messages":
        counter, limit = len, max_messages if max_messages is not None else config.MAX_HISTORY_MESSAGES
    elif mode == "tokens":
        counter, limit = approximate_token_count, max_tokens if max_tokens is not None else config.MAX_HISTORY_TOKENS
    else:
        raise ValueError("mode must be 'messages' or 'tokens'")
    if not messages:
        return []
    return trim_messages(
        messages,
        max_tokens=limit,
        token_counter=counter,
        strategy="last",
        start_on="human",
        include_system=False,
        allow_partial=False,
    )


class ChatSession:
    """Stores the user/AI messages of one conversation and trims them after every turn."""

    def __init__(
        self,
        session_id: str = "default",
        mode: str | None = None,
        max_messages: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.session_id = session_id
        self.mode = mode or config.HISTORY_TRIM_MODE
        self.max_messages = max_messages if max_messages is not None else config.MAX_HISTORY_MESSAGES
        self.max_tokens = max_tokens if max_tokens is not None else config.MAX_HISTORY_TOKENS
        self._messages: list[BaseMessage] = []
        self.turns = 0  # total question/answer turns, including trimmed ones

    def get_history(self) -> list[BaseMessage]:
        """Messages that are passed to the prompt through MessagesPlaceholder('chat_history')."""
        return list(self._messages)

    def add_turn(self, question: str, answer: str) -> None:
        """Store the user and AI messages, then trim the oldest ones if the limit is exceeded."""
        self._messages.extend([HumanMessage(content=question), AIMessage(content=answer)])
        self.turns += 1
        self._messages = trim_history(self._messages, self.mode, self.max_messages, self.max_tokens)

    def clear(self) -> None:
        self._messages = []
        self.turns = 0

    def __len__(self) -> int:
        return len(self._messages)
