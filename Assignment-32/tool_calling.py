"""Tool binding + the tool-calling flow (Tasks 5 and 6).

    User Query -> LLM -> Tool Selection -> Tool Execution -> (LLM again) -> Final Answer

The LLM is given the tool schemas with `llm.bind_tools(tools)`. It never runs a tool itself:
it only answers with `tool_calls` (name + arguments). This module executes those calls,
returns the results as ToolMessages and lets the LLM continue until it answers in plain text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app import config
from app.logger import get_logger

logger = get_logger(__name__)

TOOL_CALLING_SYSTEM_PROMPT = (
    "You are a helpful company assistant with access to tools. Decide for yourself when a tool "
    "is needed and which one. Use the calculator for any arithmetic and current_datetime for "
    "dates or times. If you need several independent facts, call several tools. Never invent "
    "facts a tool could provide. When you have what you need, answer clearly and briefly. "
    "For greetings or general chat, answer directly without a tool."
)


@dataclass
class ToolStep:
    name: str
    args: dict
    observation: str


@dataclass
class ToolCallingResult:
    query: str
    answer: str
    steps: list[ToolStep] = field(default_factory=list)
    llm_calls: int = 0
    finished: bool = True

    @property
    def tools_used(self) -> list[str]:
        return [s.name for s in self.steps]


def message_text(message: BaseMessage) -> str:
    """Plain text of a message whether its content is a string or a list of content blocks."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts).strip()


def bind_tools(llm: BaseChatModel, tools: list[BaseTool]):
    """Task 5: give the LLM the tool schemas so it can decide when to call which tool."""
    return llm.bind_tools(tools)


def execute_tool(tools_by_name: dict[str, BaseTool], name: str, args: dict) -> str:
    """Run one tool call. Failures become text the LLM can read - they never crash the loop."""
    tool = tools_by_name.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(tools_by_name)}."
    try:
        return str(tool.invoke(args))
    except Exception as exc:
        logger.warning("Tool %s failed: %s", name, exc)
        return f"Error while running {name}: {type(exc).__name__}: {exc}"


def run_tool_calling(
    llm: BaseChatModel,
    tools: list[BaseTool],
    query: str,
    max_steps: int | None = None,
    on_event: Callable[[str, dict], None] | None = None,
) -> ToolCallingResult:
    """Task 6: the full loop. `on_event(kind, data)` is called for every stage (for printing/tests).

    kinds: "llm_call", "tool_selection", "tool_execution", "final_answer"
    """
    emit = on_event or (lambda kind, data: None)
    limit = max_steps or config.TOOL_CALLING_MAX_STEPS
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = bind_tools(llm, tools)

    messages: list[BaseMessage] = [SystemMessage(content=TOOL_CALLING_SYSTEM_PROMPT), HumanMessage(content=query)]
    result = ToolCallingResult(query=query, answer="")

    for round_number in range(1, limit + 1):
        emit("llm_call", {"round": round_number})
        ai: AIMessage = llm_with_tools.invoke(messages)
        result.llm_calls += 1
        messages.append(ai)

        if not ai.tool_calls:  # the LLM chose to answer directly
            result.answer = message_text(ai)
            emit("final_answer", {"answer": result.answer})
            return result

        emit("tool_selection", {"calls": [{"name": c["name"], "args": c["args"]} for c in ai.tool_calls]})
        for call in ai.tool_calls:
            observation = execute_tool(tools_by_name, call["name"], call["args"])
            result.steps.append(ToolStep(name=call["name"], args=call["args"], observation=observation))
            emit("tool_execution", {"name": call["name"], "args": call["args"], "observation": observation})
            messages.append(ToolMessage(content=observation, tool_call_id=call["id"], name=call["name"]))

    result.finished = False
    result.answer = f"I could not finish within {limit} steps."
    emit("final_answer", {"answer": result.answer})
    return result
