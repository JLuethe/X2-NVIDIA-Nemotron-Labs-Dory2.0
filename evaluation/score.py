"""Bounded arithmetic interpreter. Never execute a model response."""

import ast
import json
import operator

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def value(node, x):
    if isinstance(node, ast.Name) and node.id == "x":
        return x
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and abs(node.value) <= 100000
    ):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -value(node.operand, x)
    if isinstance(node, ast.BinOp):
        a, b = value(node.left, x), value(node.right, x)
        if isinstance(node.op, ast.Pow) and b == 2 and abs(a) < 1000000000:
            return a * a
        return OPS[type(node.op)](a, b)
    raise ValueError


def expr(text):
    if len(text) > 160:
        raise ValueError
    node = ast.parse(text, mode="eval").body
    if sum(1 for _ in ast.walk(node)) > 32:
        raise ValueError
    return [value(node, x) for x in (-2317, -311, -9, -1, 0, 1, 7, 41, 306, 991, 2498)]


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError
    return dict(pairs)


def score(case, text):
    target = case["target"]
    text = text.strip()
    try:
        if case["group"] in ("repair", "python"):
            return expr(text) == expr(target)
        if case["group"] == "json":
            return json.dumps(
                json.loads(text, object_pairs_hook=unique), sort_keys=True
            ) == json.dumps(target, sort_keys=True)
        return text == target
    except (KeyError, ValueError, SyntaxError, ArithmeticError, RecursionError):
        return False
