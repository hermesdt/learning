"""Generate synthetic router traces: a made-up meal-logging assistant answered by a cheap and a strong model.

Each prompt gets one record per candidate model, in the shape Grad's RouterRecipe reads:

    {"id": ..., "messages": [system, user, assistant],
     "metadata": {"model": ..., "difficulty": ..., "source": "synthetic"},
     "scores": {"resolved": 0.0 | 1.0}, "metrics": {"cost_usd": ...}}

Whether a model "resolved" a prompt is drawn from a known, seeded rule (SUCCESS below), so you know the
ground truth the router should learn: send `hard` meals to the strong model and keep the rest on the cheap one.
The router only sees the messages, never `metadata.difficulty`; that field is for your own analysis.

Everything is invented. Do not add real user logs or company data. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CHEAP = "qwen/qwen3-8b"
STRONG = "qwen/qwen3-32b"
# USD per request: the same prices as Grad's examples/support_traces.jsonl (8x apart).
PRICES = {CHEAP: 0.0004, STRONG: 0.0032}
# P(resolved) per (difficulty, model): the hidden rule the router has to recover from text alone.
SUCCESS = {
    "easy": {CHEAP: 0.95, STRONG: 0.97},
    "medium": {CHEAP: 0.90, STRONG: 0.92},
    "hard": {CHEAP: 0.30, STRONG: 0.85},
}
MIX = {"easy": 0.40, "medium": 0.35, "hard": 0.25}
SYSTEM = (
    "You are the meal-logging assistant of Example Meals, a fictional app. Estimate the calories of the meal "
    "the user describes and list each item. All data here is synthetic."
)

# Standard items with an explicit, unambiguous quantity: (quantity phrase, item, kcal).
STANDARD = [
    ("1", "banana (about 120 g)", 105), ("1 large", "apple", 116), ("2", "boiled eggs", 156),
    ("200 g of", "plain greek yogurt (2% fat)", 146), ("1 slice of", "whole wheat toast", 80),
    ("30 g of", "rolled oats", 114), ("250 ml of", "semi-skimmed milk", 125), ("1 cup of", "cooked white rice", 205),
    ("150 g of", "grilled chicken breast", 248), ("1 tbsp of", "olive oil", 119), ("100 g of", "canned tuna in water", 116),
    ("1", "orange", 62), ("40 g of", "cheddar cheese", 161), ("1", "plain bagel", 277), ("20 g of", "almonds", 116),
    ("1 can of", "cola (330 ml)", 139), ("125 g of", "cooked pasta", 196), ("1", "small avocado", 160),
]
# Hard cases: homemade or restaurant dishes, vague portions, corrections, several unknowns.
DISHES = [
    "my aunt's lentil stew", "a homemade lasagna", "the office canteen's curry", "a poke bowl from a street stall",
    "leftover paella", "a smoothie I made with whatever was in the fridge", "tapas at a friend's place",
    "a burrito from the food truck", "grandma's apple pie", "a stir-fry with random vegetables", "ramen from a new place",
    "a 'healthy' salad from the gym bar", "my partner's mac and cheese", "a kebab plate", "Sunday roast leftovers",
]
VAGUE = ["a big plate of", "some of", "a bowl of", "half of", "a few bites of", "a decent portion of", "most of"]
CORRECTIONS = [
    "Actually it was less than I said, maybe two thirds.", "Oh, and I added a bit of cheese on top, not sure how much.",
    "Wait, I also had a drink with it but I forget which.", "No dressing, I think. Or maybe a little.",
    "I shared it with someone, so count roughly half?",
]
WHEN = ["for breakfast", "for lunch", "for dinner", "as a snack", "after the gym", "late at night", "this morning", ""]
OPENERS = ["Log", "I had", "Just ate", "Please add", "Can you log", "Track"]


def _standard_phrase(rng: random.Random, n: int) -> tuple[str, int]:
    picks = rng.sample(STANDARD, n)
    parts = [f"{q} {item}" for q, item, _ in picks]
    text = parts[0] if n == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return text, sum(k for _, _, k in picks)


def make_prompt(rng: random.Random, difficulty: str) -> tuple[str, str]:
    """Return (user message, a plausible reference answer) for one meal."""
    opener, when = rng.choice(OPENERS), rng.choice(WHEN)
    if difficulty == "easy":
        text, kcal = _standard_phrase(rng, 1)
        answer = f"About {kcal} kcal: {text}."
    elif difficulty == "medium":
        text, kcal = _standard_phrase(rng, rng.randint(2, 3))
        answer = f"About {kcal} kcal in total: {text}."
    else:
        text = f"{rng.choice(VAGUE)} {rng.choice(DISHES)}"
        if rng.random() < 0.5:
            extra, _ = _standard_phrase(rng, 1)
            text += f" plus {extra}"
        answer = "Roughly 550-900 kcal; the portion and recipe are uncertain, so I logged the middle of the range."
    user = " ".join(p for p in (opener, text, when) if p).strip() + "."
    if difficulty == "hard" and rng.random() < 0.6:
        user += " " + rng.choice(CORRECTIONS)
    return user, answer


def generate(n_prompts: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    levels, weights = list(MIX), list(MIX.values())
    seen: set[str] = set()
    records: list[dict] = []
    i = 0
    while len(seen) < n_prompts:
        difficulty = rng.choices(levels, weights)[0]
        user, answer = make_prompt(rng, difficulty)
        if user in seen:  # RouterRecipe groups records by exact prompt: keep prompts unique.
            continue
        seen.add(user)
        for model in (CHEAP, STRONG):
            ok = rng.random() < SUCCESS[difficulty][model]
            reply = answer if ok else "About 300 kcal."  # a fixed, often wrong guess
            records.append(
                {
                    "id": f"meal-{i:04d}-{model.split('/')[-1]}",
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": reply},
                    ],
                    "metadata": {"model": model, "difficulty": difficulty, "source": "synthetic"},
                    "scores": {"resolved": 1.0 if ok else 0.0},
                    "metrics": {"cost_usd": PRICES[model]},
                }
            )
        i += 1
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompts", type=int, default=400, help="unique prompts (2 records each); default 400")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/meal_router_traces.jsonl"))
    args = ap.parse_args()
    if args.prompts < 1:
        ap.error("--prompts must be >= 1")
    records = generate(args.prompts, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for rec in records[::2]:
        counts[rec["metadata"]["difficulty"]] = counts.get(rec["metadata"]["difficulty"], 0) + 1
    print(f"wrote {len(records)} records ({args.prompts} prompts x 2 models) to {args.out}; difficulty mix {counts}")


if __name__ == "__main__":
    main()
