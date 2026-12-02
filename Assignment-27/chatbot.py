"""
chatbot.py - a chatbot that remembers the conversation (Tasks 3, 4, 5).

    bot = Chatbot(llm, TUTOR_PROMPT, max_messages=10, max_tokens=1000)
    reply = bot.ask("Explain Python lists")     # -> Turn(answer, ...)
    reply = bot.ask("Give an example")           # understands that "an example" means "of a list"

How one question is handled:

    history (list of messages)  ->  prompt: system + MessagesPlaceholder(history) + new question  ->  LLM  ->  answer
         ^                                                                                                  |
         +---- append the question and the answer, then trim old messages if a limit is exceeded <-----------+

Two kinds of memory are kept on purpose:
    bot.history   what the model can see (trimmed: bounded size, this is the "memory")
    bot.log       every message ever exchanged, never trimmed (only for display / audit, never sent to the model)
"""

from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser

import config
from history import ChatHistory, count_tokens, trim_history
from prompts import TUTOR_PROMPT


@dataclass
class Turn:
    question: str
    answer: str
    sent_history: int        # how many past messages were sent to the model with this question
    sent_tokens: int         # approximate tokens of those past messages
    dropped: int             # how many old messages were trimmed away after this turn
    history_size: int        # messages remembered after this turn


class Chatbot:
    def __init__(self, llm, prompt=TUTOR_PROMPT, max_messages=None, max_tokens=None):
        self.chain = prompt | llm | StrOutputParser()
        self.max_messages = max_messages          # None = no limit
        self.max_tokens = max_tokens              # None = no limit
        self.history = ChatHistory()
        self.log = []                             # full transcript
        self._pre_dropped = 0

    # ------------------------------------------------------------------ memory
    def reset(self):
        self.history.clear()
        self.log = []

    def _trim(self):
        """Apply the limits to the stored history. Returns how many old messages were dropped."""
        before = len(self.history)
        self.history.replace(trim_history(self.history.messages, self.max_messages, self.max_tokens))
        return before - len(self.history)

    def _remember(self, question, answer):
        """Append the new pair, then trim. Returns how many old messages were dropped."""
        self.history.add_user(question)
        self.history.add_ai(answer)
        self.log += [("human", question), ("ai", answer)]
        return self._trim()

    # ------------------------------------------------------------------ one question
    def _inputs(self, question, extra):
        self._pre_dropped = self._trim()          # a limit that was lowered since the last turn applies at once
        return {"history": self.history.messages, "question": question, **(extra or {})}

    def ask(self, question, extra=None):
        """Answer one question using the remembered history. `extra` fills more prompt variables (e.g. catalog)."""
        inputs = self._inputs(question, extra)
        answer = self.chain.invoke(inputs).strip()
        sent = inputs["history"]
        dropped = self._pre_dropped + self._remember(question, answer)
        return Turn(question, answer, len(sent), count_tokens(sent), dropped, len(self.history))

    def stream(self, question, extra=None):
        """Yield the answer piece by piece; the history is updated when the answer is complete."""
        inputs = self._inputs(question, extra)
        parts = []
        for piece in self.chain.stream(inputs):
            parts.append(piece)
            yield piece
        self._remember(question, "".join(parts).strip())


def create_tutor_bot(llm, limited=True):
    """The Q&A chatbot of Task 5 (limits from config.py when `limited` is True)."""
    if limited:
        return Chatbot(llm, TUTOR_PROMPT, config.MAX_HISTORY_MESSAGES, config.MAX_HISTORY_TOKENS)
    return Chatbot(llm, TUTOR_PROMPT)
