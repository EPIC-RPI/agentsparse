"""Arithmetic expressions in a memory plan: numbers, names of earlier parameters, the four
operations, ``//``, ``%``, ``**``, comparisons, ``and``/``or``/``not``, ``a if c else b``,
and ``ceil``, ``floor``, ``min``, ``max``, ``int``, ``round``. Nothing else parses: no
attributes, subscripts or other calls (``ast`` checked, never ``eval``)."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

FUNCS = {"ceil": math.ceil, "floor": math.floor, "min": min, "max": max, "int": int,
         "round": round}
BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
          ast.Pow: operator.pow}
CMPOPS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
          ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


class ExprError(ValueError):
    pass


def evaluate(value: Any, env: dict[str, Any], what: str = "expression") -> Any:
    """``value`` itself when it is a number or boolean; a string is an expression over
    ``env`` (a string that names no parameter and does not parse is an error)."""
    if isinstance(value, bool | int | float):
        return value
    if not isinstance(value, str):
        raise ExprError(f"{what}: {value!r} is neither a number nor an expression")
    try:
        tree = ast.parse(value.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"{what}: cannot parse {value!r}: {exc.msg}") from None
    return _eval(tree.body, env, what)


def _eval(node: ast.AST, env: dict[str, Any], what: str) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float | str | bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ExprError(f"{what}: unknown name {node.id!r} (known: {sorted(env)})")
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
        return BINOPS[type(node.op)](_eval(node.left, env, what), _eval(node.right, env, what))
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, env, what)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return not v
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env, what)
        for op, right_node in zip(node.ops, node.comparators, strict=True):
            if type(op) not in CMPOPS:
                break
            right = _eval(right_node, env, what)
            if not CMPOPS[type(op)](left, right):
                return False
            left = right
        else:
            return True
    if isinstance(node, ast.BoolOp):
        vals = (_eval(v, env, what) for v in node.values)
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.IfExp):
        branch = node.body if _eval(node.test, env, what) else node.orelse
        return _eval(branch, env, what)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FUNCS and not node.keywords):
        return FUNCS[node.func.id](*(_eval(a, env, what) for a in node.args))
    raise ExprError(f"{what}: {ast.unparse(node)!r} is not allowed in a plan expression")
