"""Compare the seed and the optimized prompt on val and on the held-out test split.

The success criterion: the error must drop on test, not only on val. GEPA selected the optimized
prompt by its val score, so part of the val gain can be selection noise ("winner's curse").

    python compare.py
"""

from __future__ import annotations

import argparse
import difflib
import random
from pathlib import Path

from common import RESULTS, evaluate_prompt, load_env, load_split, mae, task_model


def paired_bootstrap(base: list[dict], opt: list[dict], rounds: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """95% interval of MAE(opt) - MAE(base) by resampling dishes; negative means the optimized prompt is better."""
    diffs = [o["abs_err"] - b["abs_err"] for b, o in zip(base, opt)]
    rng = random.Random(seed)
    n = len(diffs)
    samples = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(rounds))
    p_worse_or_equal = sum(s >= 0 for s in samples) / rounds
    return samples[int(0.025 * rounds)], samples[int(0.975 * rounds)], p_worse_or_equal


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="prompts/seed_prompt.txt")
    p.add_argument("--optimized", default="prompts/optimized_prompt.txt")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    load_env()
    model = task_model()
    base_prompt, opt_prompt = Path(args.base).read_text(), Path(args.optimized).read_text()

    lines = [f"# Seed vs optimized prompt (model {model})", "", "| split | seed MAE | optimized MAE | change | invalid JSON seed / opt | 95% CI of change | P(no gain) |", "|---|---|---|---|---|---|---|"]
    for split in ("val", "test"):
        dishes = load_split(split)
        base = evaluate_prompt(base_prompt, dishes, model, args.workers)
        opt = evaluate_prompt(opt_prompt, dishes, model, args.workers)
        low, high, p_none = paired_bootstrap(base, opt)
        inv_b, inv_o = sum(not r["valid"] for r in base), sum(not r["valid"] for r in opt)
        lines.append(
            f"| {split} | {mae(base):.1f} | {mae(opt):.1f} | {mae(opt) - mae(base):+.1f} | {inv_b} / {inv_o} | [{low:+.1f}, {high:+.1f}] | {p_none:.2f} |"
        )

    lines += [
        "",
        "Change < 0 means less error. A gain on val that is not on test, or a test CI that crosses 0, is likely noise.",
        "",
        "## What changed in the prompt",
        "",
        "```diff",
        *difflib.unified_diff(base_prompt.splitlines(), opt_prompt.splitlines(), "seed_prompt", "optimized_prompt", lineterm=""),
        "```",
    ]
    report = "\n".join(lines)
    print(report)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "compare.md").write_text(report + "\n")
    print(f"\nWrote {RESULTS / 'compare.md'}")


if __name__ == "__main__":
    main()
