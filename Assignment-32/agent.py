"""ReAct agent (Tasks 8, 9, 10): Think -> Act (call a tool) -> Observe -> ... -> Final Answer.

Built with LangChain's `create_react_agent` + `AgentExecutor` (they live in the
`langchain-classic` package in current LangChain) and a ReAct prompt written in this file.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool

from app import config
from app.builtin_tools import build_web_search, build_wikipedia, calculator, make_safe
from app.company_tools import CompanyToolkit
from app.logger import get_logger

logger = get_logger(__name__)

MAX_QUESTION_CHARS = 2000
STOPPED_MESSAGE = "Agent stopped due to iteration limit or time limit."

# --------------------------------------------------------------------------- #
# Task 8: the ReAct prompt
# --------------------------------------------------------------------------- #
REACT_TEMPLATE = """You are a helpful company assistant that solves problems step by step using tools.

You have access to the following tools:

{tools}

Use EXACTLY this format:

Question: the input question you must answer
Thought: think about what to do next
Action: the tool to use, must be one of [{tool_names}]
Action Input: the input for the tool
Observation: the result of the tool (it is filled in for you, never write it yourself)
... (Thought / Action / Action Input / Observation can repeat as many times as needed)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Rules:
- Use the calculator for ALL arithmetic. Never calculate in your head.
- Use current_datetime for dates, times and weekdays.
- Use company tools for company questions and wikipedia for general knowledge.
- If a tool returns an error, read it, then retry with a corrected input or use another tool.
- Never invent facts. If no tool can answer, say so in the Final Answer.
- After "Action Input:" stop and wait for the Observation.
- For greetings or simple chat no tool is needed: write "Thought: ..." and then "Final Answer: ...".

Previous conversation:
{chat_history}

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

PARSING_ERROR_MESSAGE = (
    "Invalid format. Reply with either 'Thought: ...' then 'Action: <tool name>' then "
    "'Action Input: <input>', or with 'Thought: I now know the final answer' then 'Final Answer: ...'."
)


def build_react_prompt() -> PromptTemplate:
    return PromptTemplate.from_template(REACT_TEMPLATE)


def default_tools() -> list[BaseTool]:
    """All tools of the assistant: calculator, wikipedia, web search + the company toolkit.

    Network tools are wrapped so a failure becomes an observation. If an optional package
    for a built-in tool is missing, that tool is skipped with a warning instead of crashing.
    """
    tools: list[BaseTool] = [calculator]
    for builder in (build_wikipedia, build_web_search):
        try:
            tools.append(make_safe(builder()))
        except Exception as exc:
            logger.warning("Skipping built-in tool (%s): %s", getattr(builder, "__name__", builder), exc)
    tools.extend(CompanyToolkit().get_tools())
    return tools


def build_agent_executor(
    llm: BaseChatModel, tools: list[BaseTool] | None = None, max_iterations: int | None = None
) -> AgentExecutor:
    """Task 8: attach the tools to a ReAct agent and wrap it in an executor that runs the loop."""
    tools = tools if tools is not None else default_tools()
    agent = create_react_agent(llm, tools, build_react_prompt())
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=PARSING_ERROR_MESSAGE,
        max_iterations=max_iterations or config.AGENT_MAX_ITERATIONS,
        max_execution_time=config.AGENT_MAX_SECONDS,
        return_intermediate_steps=True,
    )


# --------------------------------------------------------------------------- #
# Running the agent and reading the reasoning trace
# --------------------------------------------------------------------------- #
class AgentError(RuntimeError):
    """Raised when the agent cannot run (LLM/network failure)."""


@dataclass
class AgentStep:
    thought: str
    tool: str
    tool_input: str
    observation: str


@dataclass
class AgentRun:
    question: str
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    final_thought: str = ""
    elapsed_seconds: float = 0.0
    stopped_early: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]


class _FinishHandler(BaseCallbackHandler):
    """Captures the agent's last 'Thought: I now know the final answer' text."""

    def __init__(self) -> None:
        self.final_log = ""

    def on_agent_finish(self, finish, **kwargs) -> None:
        self.final_log = finish.log or ""


def _clean_thought(log: str, before: str) -> str:
    text = log.split(before)[0].strip()
    if text.lower().startswith("thought:"):
        text = text[len("thought:"):].strip()
    return text


class AgentAssistant:
    """A ReAct agent with short conversation memory."""

    def __init__(
        self,
        llm: BaseChatModel,
        tools: list[BaseTool] | None = None,
        memory_turns: int | None = None,
        max_iterations: int | None = None,
    ) -> None:
        self.tools = tools if tools is not None else default_tools()
        self.max_iterations = max_iterations or config.AGENT_MAX_ITERATIONS
        self.executor = build_agent_executor(llm, self.tools, self.max_iterations)
        self.memory_turns = config.AGENT_MEMORY_TURNS if memory_turns is None else memory_turns
        self._turns: list[tuple[str, str]] = []

    def _history_text(self) -> str:
        if not self._turns:
            return "(none)"
        return "\n".join(f"User: {q}\nAssistant: {a[:500]}" for q, a in self._turns)

    def ask(self, question: str) -> AgentRun:
        question = (question or "").strip()
        if not question:
            raise ValueError("Please type a question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"The question is too long (max {MAX_QUESTION_CHARS} characters).")

        handler = _FinishHandler()
        started = time.perf_counter()
        try:
            result = self.executor.invoke(
                {"input": question, "chat_history": self._history_text()},
                config={"callbacks": [handler]},
            )
        except Exception as exc:
            logger.error("Agent failed for question %r: %s: %s", question[:100], type(exc).__name__, exc)
            raise AgentError(f"The agent could not run ({type(exc).__name__}): {exc}") from exc

        steps = [
            AgentStep(
                thought=_clean_thought(action.log, "Action:"),
                tool=action.tool,
                tool_input=str(action.tool_input),
                observation=str(observation),
            )
            for action, observation in result.get("intermediate_steps", [])
        ]
        output = str(result.get("output", "")).strip()
        stopped = output == STOPPED_MESSAGE
        if stopped:
            last = steps[-1].observation[:200] if steps else "nothing yet"
            output = (f"I could not finish within the allowed steps ({self.max_iterations}). "
                      f"Last observation: {last}")
        run = AgentRun(
            question=question,
            answer=output,
            steps=steps,
            final_thought=_clean_thought(handler.final_log, "Final Answer:"),
            elapsed_seconds=time.perf_counter() - started,
            stopped_early=stopped,
        )
        if not stopped and output:
            self._turns.append((question, output))
            self._turns = self._turns[-self.memory_turns:] if self.memory_turns > 0 else []
        logger.info("Agent finished | steps=%d tools=%s time=%.2fs", len(steps), run.tools_used, run.elapsed_seconds)
        return run

    def reset(self) -> None:
        self._turns = []


def format_trace(run: AgentRun, max_observation_chars: int = 600) -> str:
    """The reasoning trace in ReAct format: Thought / Action / Action Input / Observation / Final Answer."""
    lines = [f"Question: {run.question}"]
    for step in run.steps:
        lines.append(f"Thought: {step.thought or '(none)'}")
        lines.append(f"Action: {step.tool}")
        lines.append(f"Action Input: {step.tool_input}")
        observation = " ".join(step.observation.split())
        if len(observation) > max_observation_chars:
            observation = observation[:max_observation_chars] + " ..."
        lines.append(f"Observation: {observation}")
    if not run.stopped_early:
        lines.append(f"Thought: {run.final_thought or 'I now know the final answer'}")
    lines.append(f"Final Answer: {run.answer}")
    return "\n".join(lines)
