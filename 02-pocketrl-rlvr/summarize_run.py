"""Summarize a PocketRL run from its metrics.jsonl (standard library only).

    python summarize_run.py runs/countdown-1.5b
    python summarize_run.py runs/mem-actgra runs/mem-dense
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FIELDS = ("reward", "reward_std", "frac_reward_zero_std", "completions/mean_length", "grad_norm")


def load(run: Path) -> list[dict]:
    path = run / "metrics.jsonl" if run.is_dir() else run
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if "reward" in r]


def mean(rows: list[dict], key: str) -> float:
    values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return sum(values) / len(values) if values else float("nan")


def summarize(run: Path) -> None:
    rows = load(run)
    if not rows:
        print(f"{run}: no training rows yet")
        return
    window = max(1, len(rows) // 10)
    first, last = rows[:window], rows[-window:]
    print(f"\n{run}  ({len(rows)} logged steps, averages over the first and last {window})")
    for key in FIELDS:
        print(f"  {key:26s} {mean(first, key):9.3f} -> {mean(last, key):9.3f}")
    secs = [r["seconds"] for r in rows if "seconds" in r]
    if secs:
        print(f"  {'seconds per step':26s} {sum(secs) / len(secs):9.1f}  (total {sum(secs) / 3600:.2f} h)")
    # Text sparkline of the reward, 40 buckets.
    bars = " ▁▂▃▄▅▆▇█"
    step = max(1, len(rows) // 40)
    buckets = [mean(rows[i:i + step], "reward") for i in range(0, len(rows), step)]
    print("  reward " + "".join(bars[min(8, int(b * 8))] for b in buckets))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        summarize(Path(arg))
