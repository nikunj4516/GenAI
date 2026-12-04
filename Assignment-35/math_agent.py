"""Text-to-Math agent (Tasks 2 and 3): a ReAct agent that solves word problems step by step.

Understand -> plan -> calculate with tools -> check -> answer.  Built with LangChain's
`create_react_agent` + `AgentExecutor` (in the `langchain-classic` package) with two tools:
`calculator` and `solve_equation`.  `MathSolver` also remembers the conversation, so follow-ups
such as "now add 10% to that" keep their maths context.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool

from app import config
from app.logger import get_logger
from app.math_tools import format_number, make_calculator, solve_equation

logger = get_logger(__name__)

MAX_QUESTION_CHARS = 2000
STOPPED_MESSAGE = "Agent stopped due to iteration limit or time limit."

# --------------------------------------------------------------------------- #
# The ReAct prompt for maths
# --------------------------------------------------------------------------- #
MATH_REACT_TEMPLATE = """You are a careful math tutor. You solve word problems step by step and you use tools for every calculation.

You have access to the following tools:

{tools}

Use EXACTLY this format:

Question: the problem you must solve
Thought: think about what to do next
Action: the tool to use, must be one of [{tool_names}]
Action Input: the input for the tool
Observation: the result of the tool (it is filled in for you, never write it yourself)
... (Thought / Action / Action Input / Observation can repeat as many times as needed)
Thought: I now know the final answer
Final Answer: the answer, written in the required answer format below

Method:
1. Understand: find what is asked and the known numbers, with their units.
2. Plan: split the problem into small steps.
3. Calculate: every calculation goes through a tool, one step at a time. NEVER calculate in your head.
   - Use `calculator` for arithmetic and percentages.
   - Use `solve_equation` for algebra: write the unknown as x and write multiplication explicitly (3*x).
4. Check: make sure the result is reasonable (units, sign, size). For algebra, check the solution in the problem.
5. Answer.

Percentage rules: "15% of 80" is 80 * 0.15. Increase a number by p% -> multiply by (1 + p/100).
Decrease by p% -> multiply by (1 - p/100). Percentage change = (new - old) / old * 100.
The calculator also understands `ans`, the result of the previous problem. Previous result: {last_result}

Required format of the Final Answer (use these exact labels):
Steps:
1. <what you did and the number you got>
2. <...>
Answer: <the final value with its unit; for several unknowns write all of them, e.g. "width = 8 cm, length = 19 cm">

Previous problems in this conversation:
{chat_history}

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

PARSING_ERROR_MESSAGE = (
    "Invalid format. Reply with either 'Thought: ...' then 'Action: <tool name>' then "
    "'Action Input: <input>', or with 'Thought: I now know the final answer' then 'Final Answer: ...'."
)


def build_math_prompt() -> PromptTemplate:
    return PromptTemplate.from_template(MATH_REACT_TEMPLATE)


# --------------------------------------------------------------------------- #
# Reading results
# --------------------------------------------------------------------------- #
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ANSWER_LINE = re.compile(r"(?im)^\s*\**answer\**\s*:\s*(.+)$")


def extract_answer_line(text: str) -> str:
    """The text after the last 'Answer:' label (falls back to the whole text)."""
    matches = _ANSWER_LINE.findall(text or "")
    return matches[-1].strip() if matches else (text or "").strip()


def split_answer(text: str) -> tuple[str, str]:
    """Split a final answer into (steps text, answer line). The answer line is '' if there is no label."""
    matches = list(_ANSWER_LINE.finditer(text or ""))
    if not matches:
        return (text or "").strip(), ""
    last = matches[-1]
    return text[: last.start()].strip(), last.group(1).strip()


def extract_numbers(text: str) -> list[float]:
    values = []
    for token in _NUMBER.findall(text or ""):
        try:
            values.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return values


def extract_value(answer_text: str) -> str | None:
    """First number of the 'Answer:' line as clean text (e.g. '341'), or None."""
    numbers = extract_numbers(extract_answer_line(answer_text))
    if not numbers:
        return None
    try:
        value = numbers[0]
        return format_number(int(value) if value.is_integer() and abs(value) < 1e15 else value)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Running the agent
# --------------------------------------------------------------------------- #
class MathAgentError(RuntimeError):
    """Raised when the agent cannot run (LLM/network failure)."""


@dataclass
class AgentStep:
    thought: str
    tool: str
    tool_input: str
    observation: str


@dataclass
class Turn:
    """One solved problem kept in the conversation memory."""
    question: str
    answer: str            # full final answer text (steps + answer line)
    value: str | None      # first number of the answer, used as `ans`


@dataclass
class SolveResult:
    question: str
    answer: str
    answer_line: str = ""
    value: str | None = None
    steps: list[AgentStep] = field(default_factory=list)
    final_thought: str = ""
    elapsed_seconds: float = 0.0
    stopped_early: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]


class _FinishHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        self.final_log = ""

    def on_agent_finish(self, finish, **kwargs) -> None:
        self.final_log = finish.log or ""


def _clean_thought(log: str, before: str) -> str:
    text = log.split(before)[0].strip()
    if text.lower().startswith("thought:"):
        text = text[len("thought:"):].strip()
    return text


class MathSolver:
    """Text-to-Math agent with conversation memory (one instance per user session)."""

    def __init__(self, llm: BaseChatModel, max_iterations: int | None = None, memory_turns: int | None = None) -> None:
        self.turns: list[Turn] = []
        self.last_result: str | None = None
        self.memory_turns = config.MEMORY_TURNS if memory_turns is None else memory_turns
        self.max_iterations = max_iterations or config.AGENT_MAX_ITERATIONS
        self.tools: list[BaseTool] = [make_calculator(lambda: self.last_result), solve_equation]
        agent = create_react_agent(llm, self.tools, build_math_prompt())
        self.executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=False,
            handle_parsing_errors=PARSING_ERROR_MESSAGE,
            max_iterations=self.max_iterations,
            max_execution_time=config.AGENT_MAX_SECONDS,
            return_intermediate_steps=True,
        )

    # -- memory ------------------------------------------------------------- #
    def _history_text(self) -> str:
        if not self.turns:
            return "(none)"
        parts = []
        for turn in self.turns[-self.memory_turns:] if self.memory_turns > 0 else []:
            result = f" (result: {turn.value})" if turn.value is not None else ""
            parts.append(f"Problem: {turn.question}\nSolution: {turn.answer[:700]}{result}")
        return "\n\n".join(parts) or "(none)"

    @property
    def history(self) -> list[Turn]:
        return list(self.turns)

    def reset(self) -> None:
        self.turns = []
        self.last_result = None

    # -- solving ------------------------------------------------------------ #
    def solve(self, question: str) -> SolveResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("Please type a math problem.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"The problem is too long (max {MAX_QUESTION_CHARS} characters).")

        handler = _FinishHandler()
        started = time.perf_counter()
        try:
            result = self.executor.invoke(
                {
                    "input": question,
                    "chat_history": self._history_text(),
                    "last_result": self.last_result if self.last_result is not None else "(none yet)",
                },
                config={"callbacks": [handler]},
            )
        except Exception as exc:
            logger.error("Math agent failed for %r: %s: %s", question[:100], type(exc).__name__, exc)
            raise MathAgentError(f"The agent could not run ({type(exc).__name__}): {exc}") from exc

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
            output = (f"I could not finish this problem within {self.max_iterations} steps. "
                      f"Last result: {last}")
        solved = SolveResult(
            question=question,
            answer=output,
            answer_line=extract_answer_line(output) if not stopped else "",
            value=extract_value(output) if not stopped else None,
            steps=steps,
            final_thought=_clean_thought(handler.final_log, "Final Answer:"),
            elapsed_seconds=time.perf_counter() - started,
            stopped_early=stopped,
        )
        if not stopped and output:
            self.turns.append(Turn(question=question, answer=output, value=solved.value))
            self.turns = self.turns[-max(self.memory_turns, 1):]
            if solved.value is not None:
                self.last_result = solved.value
        logger.info("Solved | steps=%d tools=%s value=%s time=%.2fs",
                    len(steps), solved.tools_used, solved.value, solved.elapsed_seconds)
        return solved


def format_trace(solved: SolveResult, max_observation_chars: int = 400) -> str:
    """The reasoning trace in ReAct format."""
    lines = [f"Question: {solved.question}"]
    for step in solved.steps:
        lines.append(f"Thought: {step.thought or '(none)'}")
        lines.append(f"Action: {step.tool}")
        lines.append(f"Action Input: {step.tool_input}")
        observation = " ".join(step.observation.split())
        if len(observation) > max_observation_chars:
            observation = observation[:max_observation_chars] + " ..."
        lines.append(f"Observation: {observation}")
    if not solved.stopped_early:
        lines.append(f"Thought: {solved.final_thought or 'I now know the final answer'}")
    lines.append(f"Final Answer: {solved.answer}")
    return "\n".join(lines)
