"""Verifiable rewards for the Countdown task, in PocketRL's reward interface.

PocketRL calls reward(prompts, completions, **row_fields) and expects one float per completion.
Extra JSONL fields (numbers, target) arrive as keyword arguments, one list entry per completion.

    pocketrl train ... --reward rewards.py:countdown
    pocketrl train ... --reward rewards.py:countdown_shaped   # variant with partial credit
"""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction

_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def evaluate(expr: str) -> tuple[Fraction, list[int]]:
    """Exact value of an expression with + - * / and integers, plus the integers it uses. Raises on anything else."""
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace("÷", "/")
    used: list[int] = []

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            used.append(node.value)
            return Fraction(node.value)
        raise ValueError(f"not allowed: {ast.dump(node)[:40]}")

    return walk(ast.parse(expr, mode="eval")), used


def check(completion: str, numbers: list[int], target: int) -> tuple[bool, bool]:
    """(well_formed, correct): well_formed = boxed, parses and uses only the given numbers."""
    expr = last_boxed(completion)
    if expr is None or len(expr) > 200:
        return False, False
    try:
        value, used = evaluate(expr)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False, False
    if Counter(used) - Counter(numbers):  # a number not given, or used too often
        return False, False
    return True, value == target


def countdown(prompts, completions, numbers, target, **kwargs):
    """1.0 if the boxed expression is valid and equals the target, else 0.0."""
    return [float(check(c, n, t)[1]) for c, n, t in zip(completions, numbers, target, strict=True)]


def countdown_shaped(prompts, completions, numbers, target, **kwargs):
    """1.0 correct, 0.1 valid expression with the wrong value, 0.0 otherwise. Compare it with `countdown`."""
    scores = []
    for c, n, t in zip(completions, numbers, target, strict=True):
        ok, correct = check(c, n, t)
        scores.append(1.0 if correct else 0.1 if ok else 0.0)
    return scores
