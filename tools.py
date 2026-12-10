"""Tools that the agent examples (action.py, duckduckgo_wikipedia.py, plan.py) can use.

A tool is just a Python function with the @tool decorator. The agent reads the function's
name, arguments and docstring to decide when to call it, so the docstring matters.
"""
import ast
import operator

import wikipedia
from ddgs import DDGS
from langchain_core.tools import tool


@tool
def wikipedia_search(query: str) -> str:
    """Look up a person, place or topic on Wikipedia and return a summary of the best match."""
    try:
        titles = wikipedia.search(query, results=1)
        if not titles:
            return f"No Wikipedia page found for {query!r}."
        page = wikipedia.page(titles[0], auto_suggest=False)
        return f"{page.title}\n{page.summary[:2000]}"
    except Exception as e:
        # Tell the agent what went wrong instead of crashing, so it can try something else
        return f"Wikipedia lookup failed: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo) for current events and recent facts."""
    try:
        results = DDGS(timeout=10).text(query, max_results=5)
    except Exception as e:
        # Search engines often block scrapers; let the agent fall back to another tool
        return f"Web search failed ({e}). Try a different tool."
    if not results:
        return "No results."
    return "\n\n".join(f"{r['title']}: {r['body']}" for r in results)


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / // % ** are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as "1743**3" or "(68000000 * 2) / 3".
    Use this for any maths: LLMs are unreliable at arithmetic."""
    try:
        # Python integers never overflow, so large results stay exact
        return str(_evaluate(ast.parse(expression.replace(",", ""), mode="eval").body))
    except Exception as e:
        return f"Could not evaluate {expression!r}: {e}"
