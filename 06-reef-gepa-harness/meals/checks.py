"""Score a diary entry against the expected one: four checks of 0.25 each.

Every task's verifier and the feedback of the recipe use this same file (make_tasks.py and lab.py copy it).
Standard library only.
"""

import json

CHECKS = ("format", "amounts", "kcal", "order")


def last_json_object(text: str) -> dict | None:
    """The last top-level JSON object in ``text`` that parses, so prose and code fences around it do not matter."""
    decoder = json.JSONDecoder()
    found, position = None, text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except (ValueError, RecursionError):
            end = position + 1
        else:
            found = value
        position = text.find("{", end)
    return found


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def same(value: object, expected: object) -> bool:
    """Equal numbers, or both null. ``true`` is no 1, and "150" is no 150."""
    if expected is None:
        return value is None
    return is_number(value) and value == expected


def evaluate(reply: str, expected: dict) -> dict[str, bool]:
    """Which checks ``reply`` passes. Without the right format, the others cannot pass."""
    failed = dict.fromkeys(CHECKS, False)
    entry = last_json_object(reply)
    if entry is None or not isinstance(entry.get("items"), list) or "total_kcal" not in entry:
        return failed
    items = entry["items"]
    if not all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in items):
        return failed
    names = [item["name"].strip().lower() for item in items]
    wanted = {item["name"]: item for item in expected["items"]}
    if len(names) != len(wanted) or set(names) != set(wanted):
        return failed
    pairs = [(item, wanted[name]) for item, name in zip(items, names)]
    return {
        "format": True,
        "amounts": all(same(item.get("grams"), want["grams"]) for item, want in pairs),
        "kcal": all(same(item.get("kcal"), want["kcal"]) for item, want in pairs)
        and same(entry["total_kcal"], expected["total_kcal"]),
        "order": names == list(wanted),
    }


def score(reply: str, expected: dict) -> float:
    return sum(evaluate(reply, expected).values()) / len(CHECKS)
