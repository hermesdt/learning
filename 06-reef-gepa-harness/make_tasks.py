"""Write small train / validation / test splits of Harbor tasks to data/<dataset>/.

    python3 make_tasks.py meals     synthetic meal-diary tasks (standard library only, seeded)
    python3 make_tasks.py aime      a subset of Reef's AIME example (needs ./setup.sh; downloads from Hugging Face)

Each split becomes data/<dataset>/<split>/ and data/<dataset>/<split>.tar.gz, the archive that Reef takes.

The meal tasks hide three house rules that the instruction does not mention, so you know what GEPA should discover:
  1. kcal per item is rounded to the nearest 5 (halves up), and the total is the sum of the rounded values;
  2. a vague amount ("a bit of") gives grams null and kcal null, and does not count in the total;
  3. items go from the most to the least kcal, with the vague one last.
All foods, amounts and values are invented. Do not add real user logs or company data.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REEF = HERE / "vendor" / "reef"
SPLITS = ("train", "validation", "test")
#: The validation split is small on purpose: GEPA pays for all of it before its first iteration (see README).
DEFAULT_SIZES = {"meals": (18, 10, 20), "aime": (15, 10, 30)}

# Made-up foods, kcal per 100 g.
FOODS = {
    "corn flatbread": 263, "lentil mash": 118, "smoked tofu": 171, "plum yogurt": 92, "barley salad": 137,
    "pumpkin soup": 46, "oat cookie": 451, "herb omelette": 162, "rice noodles": 109, "bean chili": 124,
    "apple compote": 68, "nut granola": 478, "baked carrots": 57, "cream cheese": 253, "potato wedges": 186,
    "mango sorbet": 113,
}
VAGUE = ("a bit of", "some", "a little", "a splash of", "a few bites of")
OPENINGS = ("Today I had", "Lunch was", "Just finished", "For dinner:", "Log this please:")

TASK_TOML = """version = "1.0"

[metadata]
author_name = "learning"
difficulty = "easy"
category = "structured-output"
tags = ["meals", "synthetic", "gepa"]

[verifier]
timeout_sec = 60.0

[agent]
timeout_sec = 300.0

[environment]
build_timeout_sec = 300.0
cpus = 1
memory_mb = 1024
storage_mb = 2048
gpus = 0
"""
DOCKERFILE = "FROM python:3.12-slim\nWORKDIR /workspace\n"
TEST_SH = "#!/bin/sh\nset -eu\npython3 /tests/verify.py\n"


def rounded(grams: int, per_100: int) -> int:
    """grams * per_100 / 100, to the nearest 5 with halves up, in whole numbers."""
    return (grams * per_100 + 250) // 500 * 5


def make_meal(rng: random.Random) -> tuple[str, dict]:
    """One instruction and its expected entry. Every meal exercises all three house rules."""
    while True:
        names = rng.sample(sorted(FOODS), rng.randint(3, 4))
        vague = rng.choice(names)
        grams = {name: None if name == vague else rng.randrange(35, 320, 5) for name in names}
        known = {name: rounded(amount, FOODS[name]) for name, amount in grams.items() if amount is not None}
        order = sorted(known, key=lambda name: -known[name]) + [vague]
        unrounded = any(grams[name] * FOODS[name] % 500 for name in known)
        if len(set(known.values())) == len(known) and order != names and unrounded:
            break
    parts = [f"{rng.choice(VAGUE)} {name}" if name == vague else f"{grams[name]} g of {name}" for name in names]
    table = "\n".join(f"- {name}: {FOODS[name]} kcal per 100 g" for name in names)
    instruction = (
        "Turn this meal log into one entry for the food diary.\n\n"
        f"Log: {rng.choice(OPENINGS)} {', '.join(parts[:-1])} and {parts[-1]}.\n\n"
        f"Nutrition table:\n{table}\n\n"
        "Reply with a JSON object with the keys `items` and `total_kcal`. Each item has `name` (as in the table), "
        "`grams` and `kcal`. You need no tools.\n"
    )
    items = [{"name": name, "grams": grams[name], "kcal": known.get(name)} for name in order]
    return instruction, {"items": items, "total_kcal": sum(known.values())}


def write_meal_task(task: Path, instruction: str, expected: dict) -> None:
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text(instruction, encoding="utf-8")
    (task / "task.toml").write_text(TASK_TOML, encoding="utf-8")
    (task / "environment" / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (task / "tests" / "test.sh").write_text(TEST_SH, encoding="utf-8")
    (task / "tests" / "test.sh").chmod(0o755)
    (task / "tests" / "expected.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    for name in ("checks.py", "verify.py"):
        shutil.copy(HERE / "meals" / name, task / "tests" / name)


def make_meals(out: Path, sizes: dict[str, int], seed: int) -> None:
    rng, seen = random.Random(seed), set()
    for split in SPLITS:
        number = 0
        while number < sizes[split]:
            instruction, expected = make_meal(rng)
            if instruction not in seen:
                seen.add(instruction)
                write_meal_task(out / split / f"meals-{split}-{number:03}", instruction, expected)
                number += 1


def make_aime(out: Path, sizes: dict[str, int]) -> None:
    """The first tasks of each split that Reef's own script writes."""
    full = out.parent / "aime-full"
    if not (full / "test.tar.gz").is_file():
        python = REEF / ".venv" / "bin" / "python"
        if not python.exists():
            raise SystemExit("run ./setup.sh first")
        shutil.rmtree(full, ignore_errors=True)
        subprocess.run([python, "recipes/gepa/examples/aime/tasks.py", full], cwd=REEF, check=True)
    for split in SPLITS:
        tasks = sorted(path for path in (full / split).iterdir() if path.is_dir())
        if sizes[split] > len(tasks):
            raise SystemExit(f"aime has only {len(tasks)} {split} tasks")
        for task in tasks[: sizes[split]]:
            shutil.copytree(task, out / split / task.name)


def pack(out: Path) -> None:
    for split in SPLITS:
        with tarfile.open(out / f"{split}.tar.gz", "w:gz") as archive:
            for task in sorted((out / split).iterdir()):
                archive.add(task, arcname=task.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write small splits of Harbor tasks.")
    parser.add_argument("dataset", choices=sorted(DEFAULT_SIZES))
    parser.add_argument("--sizes", type=int, nargs=3, metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--seed", type=int, default=0, help="meals only")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    args = parser.parse_args()
    sizes = dict(zip(SPLITS, args.sizes or DEFAULT_SIZES[args.dataset]))
    if min(sizes.values()) < 1:
        parser.error("each split needs at least one task")
    out = args.data.resolve() / args.dataset
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if args.dataset == "meals":
        make_meals(out, sizes, args.seed)
    else:
        make_aime(out, sizes)
    pack(out)
    print(f"{out}: " + ", ".join(f"{count} {split}" for split, count in sizes.items()))


if __name__ == "__main__":
    main()
