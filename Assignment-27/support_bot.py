"""
support_bot.py - the stateful customer support chatbot (Task 6).

It combines three things:
    1. conversation history   (Chatbot: remembers the customer's name, order number, earlier questions)
    2. trimming               (old messages are dropped when the limits of config.py are exceeded)
    3. catalog facts          (movies mentioned by the customer are looked up in the CSV and given to the model)

Follow-up questions such as "What is its rating?" contain no title, so the bot keeps the movies of the last
question that named one (`active_movies`) and keeps giving their facts to the model.
"""

import config
from catalog import Catalog
from chatbot import Chatbot
from prompts import SUPPORT_PROMPT


class SupportBot:
    def __init__(self, llm, max_messages=config.MAX_HISTORY_MESSAGES, max_tokens=config.MAX_HISTORY_TOKENS, catalog=None):
        self.catalog = catalog or Catalog()
        self.bot = Chatbot(llm, SUPPORT_PROMPT, max_messages, max_tokens)
        self.active_movies = []                    # the movies the conversation is currently about

    @property
    def history(self):
        return self.bot.history

    @property
    def log(self):
        return self.bot.log

    def reset(self):
        self.bot.reset()
        self.active_movies = []

    def _prepare(self, question):
        found = self.catalog.find(question)
        if found:
            self.active_movies = found
        return {"catalog": self.catalog.excerpt(self.active_movies)}

    def ask(self, question):
        return self.bot.ask(question, extra=self._prepare(question))

    def stream(self, question):
        return self.bot.stream(question, extra=self._prepare(question))
