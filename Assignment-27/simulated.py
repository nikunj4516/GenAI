"""
simulated.py - a SIMULATED chat model for demonstrations that need no LLM.

RecordingModel does not understand anything: it answers "(simulated reply N)" and RECORDS exactly which
messages it was given. That makes it perfect for showing what the history / trimming code sends to a model.
Every task that uses it says so on screen, so simulated text is never mistaken for a real answer.
"""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class RecordingModel(RunnableLambda):
    def __init__(self):
        self.received = []                         # one list of messages per call
        super().__init__(self._reply, name="simulated_model")

    def _reply(self, prompt_value):
        messages = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else list(prompt_value)
        self.received.append(messages)
        return AIMessage(content=f"(simulated reply {len(self.received)})")
