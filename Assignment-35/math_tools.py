"""Math tools for the agent: a safe calculator and an equation solver.

Neither tool uses eval(): expressions are parsed with Python's `ast` module and only
numbers, + - * / // % **, parentheses and a few math functions are allowed.
Both tools return readable text (never raise), so the agent can read an error and retry.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from typing import Callable

import sympy
from langchain_core.tools import BaseTool, tool

# --------------------------------------------------------------------------- #
# Shared text clean-up
# --------------------------------------------------------------------------- #
_THOUSANDS = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+)(?![\d,])")
_PERCENT_OF = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s+", re.IGNORECASE)
# a '%' is a percent sign when followed by end / operator / ')' / 'of'; otherwise it is modulo
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%(?=\s*(?:$|[+\-*/)]|of\b))", re.IGNORECASE)
_MAX_EXPONENT = 1000
_MAX_LENGTH = 200


def clean_expression(text: str) -> str:
    """Normalise what an LLM typically writes: 2,450 / 15% of 80 / 3^2 / x / currency signs."""
    expr = (text or "").strip().strip("`").strip()
    for symbol in "$\u20b9\u20ac\u00a3":
        expr = expr.replace(symbol, "")
    expr = (expr.replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/")
            .replace("\u2212", "-"))
    expr = _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), expr)
    expr = _PERCENT_OF.sub(lambda m: f"({m.group(1)}/100)*", expr)
    expr = _PERCENT.sub(lambda m: f"({m.group(1)}/100)", expr)
    return expr.strip()


def format_number(value) -> str:
    if isinstance(value, bool):
        raise ValueError("not a number")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("result is not a finite number")
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.10g}"
    raise ValueError("not a number")


# --------------------------------------------------------------------------- #
# Calculator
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


def _eval(node: ast.AST, ans):
    if isinstance(node, ast.Expression):
        return _eval(node.body, ans)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left, ans), _eval(node.right, ans)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError("exponent is too large")
            result = _BINARY[ast.Pow](left, right)
            if isinstance(result, int) and result.bit_length() > 4000:
                raise ValueError("number is too large")
            return result
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand, ans))
    if isinstance(node, ast.Name):
        if node.id == "ans":
            if ans is None:
                raise ValueError("there is no previous result yet, so 'ans' cannot be used")
            return ans
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        return _FUNCTIONS[node.func.id](*[_eval(arg, ans) for arg in node.args])
    raise ValueError("unsupported expression")


def _parse_number(text: str | None):
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return None


def evaluate_expression(expression: str, ans: str | None = None) -> str:
    """Evaluate arithmetic safely and return the formatted result.

    Raises ValueError / ZeroDivisionError on bad input. `ans` is the previous result (text).
    """
    expr = clean_expression(expression)
    if not expr:
        raise ValueError("empty expression")
    if len(expr) > _MAX_LENGTH:
        raise ValueError("expression is too long")
    try:
        result = _eval(ast.parse(expr, mode="eval"), _parse_number(ans))
    except SyntaxError as exc:
        raise ValueError("invalid syntax") from exc
    except OverflowError as exc:
        raise ValueError("number is too large") from exc
    return format_number(result)


def make_calculator(get_ans: Callable[[], str | None] = lambda: None) -> BaseTool:
    """Build the calculator tool. `get_ans()` returns the previous result so 'ans' works across turns."""

    @tool("calculator")
    def calculator(expression: str) -> str:
        """Evaluate ONE arithmetic expression and return the number. Use it for EVERY calculation.
        Input: a plain expression such as '3 * 45 + 2 * 12', '2400 * 0.85 * 1.18' or '(25 - 7) / 3'.
        Percentages: '15% of 80' or '80 * 0.15'. 'ans' means the result of the previous question.
        Supports + - * / // % ** ( ), sqrt, abs, round, min, max, pow, log, sin, cos, tan, pi, e."""
        try:
            return evaluate_expression(expression, get_ans())
        except ZeroDivisionError:
            return "Error: division by zero."
        except (ValueError, TypeError, OverflowError) as exc:
            return f"Error: could not evaluate '{expression}' ({exc}). Send one plain arithmetic expression."

    return calculator


# --------------------------------------------------------------------------- #
# Equation solver (algebra)
# --------------------------------------------------------------------------- #
_IMPLICIT_MULT = re.compile(r"(?<=[0-9)])\s*(?=[A-Za-z(])")  # 3x -> 3*x, 2(x+1) -> 2*(x+1)
_MAX_SYMBOLIC_EXPONENT = 10


def _to_sympy(node: ast.AST, symbols: dict):
    if isinstance(node, ast.Expression):
        return _to_sympy(node.body, symbols)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return sympy.Rational(str(node.value))
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return sympy.pi
        if re.fullmatch(r"[A-Za-z]", node.id) and node.id != "e":
            return symbols.setdefault(node.id, sympy.Symbol(node.id, real=True))
        raise ValueError(f"unknown name '{node.id}' (use single letters for unknowns)")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _to_sympy(node.operand, symbols)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left, right = _to_sympy(node.left, symbols), _to_sympy(node.right, symbols)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ValueError("division by zero")
            return left / right
        if isinstance(node.op, ast.Pow):
            if not right.is_number or abs(right) > _MAX_SYMBOLIC_EXPONENT:
                raise ValueError(f"exponents must be numbers up to {_MAX_SYMBOLIC_EXPONENT}")
            return left ** right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and len(node.args) == 1:
        argument = _to_sympy(node.args[0], symbols)
        if node.func.id == "sqrt":
            return sympy.sqrt(argument)
        if node.func.id == "abs":
            return sympy.Abs(argument)
    raise ValueError("unsupported expression")


def _format_solution(value) -> str:
    if value.is_Integer:
        return str(int(value))
    return f"{value} (= {float(value):.6g})"


def solve_equation_text(equation: str) -> str:
    """Solve a one-unknown equation, e.g. '3*x + 7 = 25'. Raises ValueError on bad input."""
    text = clean_expression(equation)
    text = _IMPLICIT_MULT.sub("*", text)
    if not text:
        raise ValueError("empty equation")
    if len(text) > _MAX_LENGTH:
        raise ValueError("equation is too long")
    if text.count("=") != 1 or any(op in text for op in ("==", "<=", ">=", "!=")):
        raise ValueError("write exactly one '=' sign, like '3*x + 7 = 25'")
    left_text, right_text = (part.strip() for part in text.split("="))
    if not left_text or not right_text:
        raise ValueError("both sides of the equation are needed")

    symbols: dict = {}
    try:
        left = _to_sympy(ast.parse(left_text, mode="eval"), symbols)
        right = _to_sympy(ast.parse(right_text, mode="eval"), symbols)
    except SyntaxError as exc:
        raise ValueError("invalid syntax") from exc

    if not symbols:
        raise ValueError("there is no unknown letter to solve for")
    if len(symbols) > 1:
        raise ValueError(f"only one unknown is supported, found: {', '.join(sorted(symbols))}")
    (name, symbol), = symbols.items()

    solutions = sympy.solveset(sympy.Eq(left, right), symbol, domain=sympy.S.Reals)
    if solutions == sympy.S.EmptySet:
        return "No real solution."
    if solutions == sympy.S.Reals:
        return f"Every real value of {name} is a solution (the equation is always true)."
    if not isinstance(solutions, sympy.FiniteSet):
        return f"{name} in {solutions}"
    ordered = sorted(solutions, key=lambda s: float(s))
    return ", ".join(f"{name} = {_format_solution(s)}" for s in ordered)


@tool
def solve_equation(equation: str) -> str:
    """Solve an algebra equation with ONE unknown and return its value(s). Use it for 'solve for x' problems
    and word problems that turn into an equation.
    Input: ONE equation with a single unknown letter, e.g. '3*x + 7 = 25' or 'x + (x + 1) = 85'
    or 'x**2 - 5*x + 6 = 0'. Write multiplication explicitly (3*x). Quadratics return both roots."""
    try:
        return solve_equation_text(equation)
    except (ValueError, TypeError, ZeroDivisionError, sympy.SympifyError) as exc:
        return f"Error: could not solve '{equation}' ({exc})."
