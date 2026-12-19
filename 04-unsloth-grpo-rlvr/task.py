"""Synthetic order-extraction task: generator, prompts and an exact checker (standard library only).

Each example is a short, made-up order message. The model must return one JSON object:

    {"customer": "<name>", "n_items": <active line count>, "total_cents": <order total in cents>}

Difficulty comes from the number of lines, cancelled lines (to ignore), varied phrasing and an optional
coupon. Everything is generated from a seed, so the data is deterministic and contains no real data.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

FIRST_NAMES = [
    "Ana", "Bruno", "Chen", "Dara", "Elif", "Farid", "Greta", "Hugo", "Ines", "Jonas", "Kofi", "Lena",
    "Mateo", "Nadia", "Oskar", "Priya", "Quinn", "Rosa", "Sven", "Tariq", "Uma", "Viktor", "Wen", "Yara",
]
LAST_NAMES = [
    "Alvarez", "Berg", "Costa", "Dubois", "Eriksen", "Fischer", "Garcia", "Haddad", "Ivanova", "Jensen",
    "Kowalski", "Lopez", "Moreau", "Novak", "Okafor", "Petrov", "Rossi", "Silva", "Tanaka", "Weber",
]
# (name, unit price in cents)
PRODUCTS = [
    ("blue mug", 750), ("notebook", 399), ("desk lamp", 2499), ("usb cable", 899), ("water bottle", 1250),
    ("pack of pens", 475), ("mouse pad", 1099), ("phone stand", 1599), ("tea sampler", 1875), ("backpack", 4999),
    ("sticky notes", 325), ("headphones", 5999), ("plant pot", 1425), ("wall clock", 2150), ("candle", 950),
]

LINE_TEMPLATES = [
    "{qty} x {name} @ ${price}",
    "{name}: {qty} units at ${price} each",
    "qty {qty} of {name}, ${price} per unit",
    "{qty}× {name} (${price} ea.)",
]
CANCELLED_TEMPLATES = [
    "{qty} x {name} @ ${price} (CANCELLED)",
    "{name}: {qty} units at ${price} each - removed by customer",
    "[cancelled] qty {qty} of {name}, ${price} per unit",
]
HEADERS = [
    "Order from {customer}:",
    "New order. Customer: {customer}.",
    "Hi! This is {customer}, I'd like to order:",
    "Customer {customer} placed the following order:",
]

KEYS = ("customer", "n_items", "total_cents")
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
MAX_ANSWER_CHARS = 2000  # longer answer blocks are not parsed (guards against huge outputs)


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


@dataclass(frozen=True)
class Level:
    min_lines: int
    max_lines: int
    p_cancel: float
    p_coupon: float


LEVELS = {
    "easy": Level(1, 2, 0.0, 0.0),
    "medium": Level(2, 4, 0.25, 0.2),
    "hard": Level(4, 6, 0.35, 0.4),
}


def make_example(rng: random.Random, level: str = "medium") -> dict:
    """Return {"text", "answer" (JSON string), "level"} for one random order."""
    cfg = LEVELS[level]
    customer = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    n_lines = rng.randint(cfg.min_lines, cfg.max_lines)
    products = rng.sample(PRODUCTS, n_lines)
    lines, n_active, total = [], 0, 0
    for name, price in products:
        qty = rng.randint(1, 5)
        cancelled = n_active > 0 and rng.random() < cfg.p_cancel  # keep at least one active line
        template = rng.choice(CANCELLED_TEMPLATES if cancelled else LINE_TEMPLATES)
        lines.append("- " + template.format(qty=qty, name=name, price=_money(price)))
        if not cancelled:
            n_active += 1
            total += qty * price
    rng.shuffle(lines)
    if lines and all("cancel" in l.lower() or "removed" in l.lower() for l in lines):
        raise AssertionError("generator bug: no active line")
    footer = ""
    if rng.random() < cfg.p_coupon and total > 1000:
        coupon = rng.choice([200, 500, 1000])
        total -= coupon
        footer = f"\nCoupon applied: -${_money(coupon)} off the order total."
    text = rng.choice(HEADERS).format(customer=customer) + "\n" + "\n".join(lines) + footer
    answer = {"customer": customer, "n_items": n_active, "total_cents": total}
    return {"text": text, "answer": json.dumps(answer), "level": level}


# ---------------------------------------------------------------- prompts

BARE_INSTRUCTION = (
    "Return a JSON object with the keys customer, n_items and total_cents inside <answer></answer>."
)

WRAPPED_SYSTEM = """You extract structured data from customer orders.

Rules:
- customer: the customer's full name, exactly as written.
- n_items: the number of order lines that are NOT cancelled or removed.
- total_cents: the order total in integer cents: sum of quantity x unit price over the active lines,
  minus any coupon. Example: $12.50 is 1250.
- Think step by step in a few short lines, then write only the JSON object inside <answer></answer>.
- Write exactly one <answer> block and nothing after it."""

# A fixed worked example. Its customer name is not in FIRST_NAMES/LAST_NAMES, so it cannot leak into a split.
WRAPPED_EXAMPLE_ORDER = """Order from Zoe Marsh:
- 2 x notebook @ $3.99
- 1 x candle @ $9.50 (CANCELLED)
- usb cable: 1 units at $8.99 each"""
WRAPPED_EXAMPLE_REPLY = """Active lines: 2 x 399 = 798 and 1 x 899 = 899. The candle is cancelled.
Total = 798 + 899 = 1697 cents, 2 active lines.
<answer>{"customer": "Zoe Marsh", "n_items": 2, "total_cents": 1697}</answer>"""


def build_prompt(text: str, style: str) -> list[dict]:
    """Conversational prompt for TRL / chat templates. style: 'bare' or 'wrapped'."""
    if style == "bare":
        return [{"role": "user", "content": f"{text}\n\n{BARE_INSTRUCTION}"}]
    if style == "wrapped":
        return [
            {"role": "system", "content": WRAPPED_SYSTEM},
            {"role": "user", "content": WRAPPED_EXAMPLE_ORDER},
            {"role": "assistant", "content": WRAPPED_EXAMPLE_REPLY},
            {"role": "user", "content": text},
        ]
    raise ValueError(f"unknown prompt style: {style!r}")


# ---------------------------------------------------------------- checking

def completion_text(completion) -> str:
    """TRL passes a string (standard format) or a list of messages (conversational format)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(m.get("content", "") for m in completion if isinstance(m, dict) and isinstance(m.get("content"), str))
    return ""


def _reject_constant(name: str):
    raise ValueError(f"non-finite number {name}")


def _loads(s: str):
    return json.loads(s, parse_constant=_reject_constant)


def answer_blocks(text: str) -> list[str]:
    return ANSWER_RE.findall(text)


def parse_lenient(text: str) -> dict | None:
    """Correctness parser: last <answer> block, first JSON object in it. None if nothing usable."""
    blocks = answer_blocks(text)
    if not blocks:
        return None
    block = blocks[-1]
    if len(block) > MAX_ANSWER_CHARS:
        return None
    start = block.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(block[start:])
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def format_ok(text: str) -> bool:
    """Strict format: one <answer> block, nothing after it, exactly the three keys with the right types."""
    blocks = answer_blocks(text)
    if len(blocks) != 1 or len(blocks[0]) > MAX_ANSWER_CHARS:
        return False
    if text.rstrip()[-len("</answer>"):] != "</answer>":
        return False
    try:
        obj = _loads(blocks[0].strip())
    except (ValueError, RecursionError):
        return False
    if not isinstance(obj, dict) or set(obj) != set(KEYS):
        return False
    return (
        isinstance(obj["customer"], str)
        and type(obj["n_items"]) is int
        and type(obj["total_cents"]) is int
    )


def _as_int(v) -> int | None:
    if type(v) is int:
        return v
    if isinstance(v, str) and re.fullmatch(r"-?\d{1,12}", v.strip()):
        return int(v.strip())
    return None


def _norm_name(v) -> str | None:
    return " ".join(v.split()).casefold() if isinstance(v, str) else None


def field_scores(text: str, answer_json: str) -> dict[str, bool]:
    """Per-field correctness with a lenient parser (ints may be digit strings, names are case/space-normalized)."""
    gold = _loads(answer_json)
    pred = parse_lenient(text) or {}
    return {
        "customer": _norm_name(pred.get("customer")) == _norm_name(gold["customer"]),
        "n_items": _as_int(pred.get("n_items")) == gold["n_items"],
        "total_cents": _as_int(pred.get("total_cents")) == gold["total_cents"],
    }


def is_correct(text: str, answer_json: str) -> bool:
    return all(field_scores(text, answer_json).values())
