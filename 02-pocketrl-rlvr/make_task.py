"""Generate a Countdown task: reach a target number with + - * / and the given numbers (each at most once).

Every row is solvable by construction (the target comes from a random expression over the numbers).
The answer is checked automatically by rewards.py, which is what makes it a verifiable-reward (RLVR) task.

    python make_task.py                      # data/countdown_train.jsonl (2000) + data/countdown_test.jsonl (200)
    python make_task.py --numbers 3          # easier
"""

from __future__ import annotations

import argparse
import json
import random
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PROMPT = (
    "Using the numbers {numbers}, write an arithmetic expression that equals {target}. "
    "You may use + - * / and parentheses, and each number at most once. "
    "Put only the final expression inside \\boxed{{}}, for example \\boxed{{(3 + 5) * 2}}."
)


def random_target(nums: list[int], rng: random.Random) -> int | None:
    """Combine the numbers in random order with random operators; keep positive integer results."""
    values = [Fraction(n) for n in nums]
    rng.shuffle(values)
    acc = values[0]
    for v in values[1:]:
        op = rng.choice("+-*/")
        if op == "+":
            acc += v
        elif op == "-":
            acc -= v
        elif op == "*":
            acc *= v
        elif v != 0:
            acc /= v
    if acc.denominator == 1 and 1 <= acc <= 999:
        return int(acc)
    return None


def make_rows(count: int, k: int, rng: random.Random, seen: set) -> list[dict]:
    rows = []
    while len(rows) < count:
        nums = [rng.randint(1, 25) for _ in range(k)]
        target = random_target(nums, rng)
        key = (tuple(sorted(nums)), target)
        if target is None or key in seen:
            continue
        seen.add(key)
        rows.append({"prompt": PROMPT.format(numbers=", ".join(map(str, nums)), target=target),
                     "numbers": nums, "target": target})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--test", type=int, default=200)
    p.add_argument("--numbers", type=int, default=4, help="numbers per problem (3 = easier, 5 = harder)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng, seen = random.Random(args.seed), set()
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    for name, count in (("train", args.train), ("test", args.test)):
        path = out / f"countdown_{name}.jsonl"
        with path.open("w") as f:
            for row in make_rows(count, args.numbers, rng, seen):
                f.write(json.dumps(row) + "\n")
        print(f"Wrote {path} ({count} rows)")


if __name__ == "__main__":
    main()
