"""Generate the train / eval / eval_hard splits as JSONL (standard library only).

    python make_data.py                    # 2000 train, 300 eval, 300 eval_hard into data/
    python make_data.py --train 200 --eval 50 --out /tmp/rlvr-data

Train and eval use different seeds and any eval order whose text also appears in train is dropped,
so the held-out split never repeats a training prompt. eval_hard uses only the "hard" level
(4-6 lines, more cancellations and coupons) to check generalization beyond the training mix.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from task import make_example

TRAIN_MIX = (("easy", 0.3), ("medium", 0.5), ("hard", 0.2))


def generate(n: int, seed: int, mix, exclude: set[str] = frozenset()) -> list[dict]:
    rng = random.Random(seed)
    levels, weights = zip(*mix)
    rows, seen = [], set(exclude)
    attempts = 0
    while len(rows) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError("could not generate enough unique examples; lower n")
        ex = make_example(rng, rng.choices(levels, weights)[0])
        if ex["text"] in seen:
            continue
        seen.add(ex["text"])
        ex["id"] = f"s{seed}-{len(rows):05d}"
        rows.append(ex)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--eval-hard", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = generate(args.train, args.seed, TRAIN_MIX)
    train_texts = {r["text"] for r in train}
    evals = generate(args.eval, args.seed + 1, TRAIN_MIX, exclude=train_texts)
    hard = generate(args.eval_hard, args.seed + 2, (("hard", 1.0),), exclude=train_texts | {r["text"] for r in evals})
    for name, rows in (("train", train), ("eval", evals), ("eval_hard", hard)):
        write_jsonl(out / f"{name}.jsonl", rows)
        counts = {lvl: sum(r["level"] == lvl for r in rows) for lvl in ("easy", "medium", "hard")}
        print(f"{name:9s} {len(rows):5d} rows  {counts}  -> {out / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
