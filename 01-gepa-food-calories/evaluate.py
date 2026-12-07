"""Score one prompt on one split: mean absolute error (kcal) and invalid-JSON count.

    python evaluate.py --prompt prompts/seed_prompt.txt --split val
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import RESULTS, evaluate_prompt, load_env, load_split, mae, task_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="prompts/seed_prompt.txt")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    load_env()
    prompt = Path(args.prompt).read_text()
    rows = evaluate_prompt(prompt, load_split(args.split), task_model(), args.workers)

    invalid = sum(not r["valid"] for r in rows)
    print(f"{args.prompt} on {args.split} ({len(rows)} dishes, model {task_model()}):")
    print(f"  MAE {mae(rows):.1f} kcal, invalid JSON {invalid}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{Path(args.prompt).stem}_{args.split}.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dish_id", "kcal", "pred", "abs_err", "valid", "raw"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  per-dish results: {out}")


if __name__ == "__main__":
    main()
