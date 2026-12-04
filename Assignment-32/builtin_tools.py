"""Built-in tools (Task 2): Calculator, Wikipedia, Web search (DuckDuckGo).

Wikipedia and DuckDuckGo are LangChain's own community tools. LangChain no longer ships a
maintained calculator tool (the old llm-math chain is deprecated), so the calculator here is
a small tool built on a safe AST evaluator - it never calls eval().
"""
from __future__ import annotations

import ast
import math
import operator
import re

from langchain_core.tools import BaseTool, StructuredTool, tool

from app import config

# --------------------------------------------------------------------------- #
# Calculator (safe expression evaluator)
# --------------------------------------------------------------------------- #
_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "pow": pow,
    "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "floor": math.floor, "ceil": math.ceil,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000
_THOUSANDS = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+)(?![\d,])")


def _eval(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent is too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        return _FUNCTIONS[node.func.id](*[_eval(arg) for arg in node.args])
    raise ValueError("unsupported expression")


def evaluate_expression(expression: str) -> str:
    """Evaluate arithmetic safely. Raises ValueError / ZeroDivisionError on bad input."""
    expr = (expression or "").strip().strip("`").replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/")
    expr = _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), expr)  # "2,450" -> "2450"
    if not expr:
        raise ValueError("empty expression")
    if len(expr) > 200:
        raise ValueError("expression is too long")
    try:
        result = _eval(ast.parse(expr, mode="eval"))
    except SyntaxError as exc:
        raise ValueError("invalid syntax") from exc
    except OverflowError as exc:
        raise ValueError("number is too large") from exc
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise ValueError("result is not a finite number")
        if result.is_integer() and abs(result) < 1e15:
            return str(int(result))
        return f"{result:.10g}"
    return str(result)


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression and return the numeric result. Use it for ANY arithmetic.
    Input: a plain expression such as '2450 * 0.18 + 125' or 'sqrt(144) / 3'.
    Write percentages as decimals (15% of 2480 -> '2480 * 0.15'). Supports + - * / // % ** ( ),
    sqrt, abs, round, min, max, pow, log, sin, cos, tan, pi and e."""
    try:
        return evaluate_expression(expression)
    except ZeroDivisionError:
        return "Error: division by zero."
    except (ValueError, TypeError) as exc:
        return f"Error: could not evaluate '{expression}' ({exc}). Send a plain arithmetic expression."


# --------------------------------------------------------------------------- #
# Wikipedia + web search (LangChain community tools)
# --------------------------------------------------------------------------- #
def build_wikipedia() -> BaseTool:
    from langchain_community.tools import WikipediaQueryRun
    from langchain_community.utilities import WikipediaAPIWrapper

    wrapper = WikipediaAPIWrapper(
        top_k_results=config.WIKIPEDIA_TOP_K, doc_content_chars_max=config.WIKIPEDIA_MAX_CHARS, lang="en"
    )
    return WikipediaQueryRun(api_wrapper=wrapper)


def build_web_search() -> BaseTool:
    from langchain_community.tools import DuckDuckGoSearchRun
    from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

    return DuckDuckGoSearchRun(api_wrapper=DuckDuckGoSearchAPIWrapper(max_results=config.SEARCH_MAX_RESULTS))


def get_builtin_tools() -> list[BaseTool]:
    """The three tools of Task 2: calculator, wikipedia, duckduckgo_search."""
    return [calculator, build_wikipedia(), build_web_search()]


# --------------------------------------------------------------------------- #
# Error-tolerant wrapper
# --------------------------------------------------------------------------- #
def make_safe(base_tool: BaseTool) -> BaseTool:
    """Wrap a tool so network/API failures become an *observation* instead of crashing the agent.

    The agent can then read the error and try another tool or another input.
    """

    field_names = list(base_tool.args)  # e.g. ["query"]

    def run(*args, **kwargs) -> str:
        # The text-based ReAct agent passes a plain string (positional); tool calling passes a dict.
        if args:
            kwargs = {**dict(zip(field_names, args)), **kwargs}
        try:
            return str(base_tool.invoke(kwargs))
        except Exception as exc:
            return f"Error while running {base_tool.name}: {type(exc).__name__}: {exc}"

    return StructuredTool.from_function(
        func=run, name=base_tool.name, description=base_tool.description, args_schema=base_tool.args_schema
    )
