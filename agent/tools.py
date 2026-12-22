"""The three tools the agent can call: calculator, clock, place lookup.

All of them are local and deterministic. Nothing here reaches the network, so a
tool result in a transcript can be reproduced from the repo alone.
"""
from __future__ import annotations

import ast
import json
import math
import operator
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "places.json"

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

# A model-supplied exponent must not be able to hang the turn by asking for
# an integer with millions of digits (e.g. 10**10000 or 9**9**9). Cap the
# estimated size of a power's result before computing it.
_MAX_POW_RESULT_DIGITS = 1000
_MAX_POW_EXPONENT = 10000


def _pow(base: float, exponent: float) -> float:
    if abs(exponent) > _MAX_POW_EXPONENT:
        raise ValueError("exponent too large")
    if exponent > 0 and abs(base) > 1:
        estimated_digits = exponent * math.log10(abs(base))
        if estimated_digits > _MAX_POW_RESULT_DIGITS:
            raise ValueError("power result too large")
    try:
        return operator.pow(base, exponent)
    except OverflowError as error:
        raise ValueError("power result too large") from error


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return _pow(_eval(node.left), _eval(node.right))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _eval(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    raise ValueError("unsupported expression")


def calc(expression: str) -> str:
    """Evaluate an arithmetic expression. Returns the number as text."""
    cleaned = str(expression).translate(_ARABIC_DIGITS).replace("×", "*").replace("÷", "/").replace("٪", "%")
    value = _eval(ast.parse(cleaned, mode="eval"))
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, float):
        value = round(value, 4)
    return str(value)


def now(city: str = "Cairo") -> str:
    """Current local date and time in Cairo."""
    try:
        from zoneinfo import ZoneInfo

        stamp = datetime.now(ZoneInfo("Africa/Cairo"))
        label = "Africa/Cairo"
    except Exception:  # no tz database on the machine
        stamp = datetime.now(timezone(timedelta(hours=2)))
        label = "UTC+2"
    return f"{stamp.strftime('%Y-%m-%d %H:%M')} ({label})"


def lookup_place(name: str) -> str:
    """Look a place up in the local places file. Says so when it is not there."""
    wanted = str(name).strip()
    places = json.loads(DATA.read_text(encoding="utf-8"))
    for key, entry in places.items():
        if key in wanted or wanted in key or any(alias in wanted for alias in entry.get("aliases", [])):
            return f"{key}: {entry['note']}"
    return f"مفيش عندي أي معلومة عن «{wanted}». مش موجود في الدليل اللي معايا."


TOOLS = {
    "calc": {
        "description": "حساب عملية حسابية. الوسيط: expression (نص زي \"35-12\").",
        "call": calc,
    },
    "now": {
        "description": "تاريخ ووقت النهاردة في القاهرة. مفيش وسايط.",
        "call": now,
    },
    "lookup_place": {
        "description": "تدوير على مكان أو منطقة في الدليل المحلي. الوسيط: name (نص).",
        "call": lookup_place,
    },
}


def call_tool(name: str, arguments: dict | None = None) -> str:
    """Run one tool by name and return its result as text, or an error line."""
    spec = TOOLS.get(name)
    if spec is None:
        return f"error: مفيش أداة اسمها {name}. المتاح: {', '.join(TOOLS)}"
    arguments = arguments or {}
    try:
        if name == "now":
            return spec["call"]()
        if name == "calc":
            return spec["call"](arguments.get("expression", ""))
        return spec["call"](arguments.get("name", ""))
    except Exception as error:  # a bad argument must not kill the turn
        return f"error: {type(error).__name__}: {error}"
