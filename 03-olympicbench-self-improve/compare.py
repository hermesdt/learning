"""Compare the seed controller with a winner on the selection seeds AND on held-out seeds.

    python compare.py                       # newest runs/*/best_policy.py
    python compare.py --best improve-20261214-101500
    python compare.py --reference           # also show OlympicBench's reference policy (the ceiling to beat)

The winner was picked on the selection seeds, so its gain there is biased upward. The held-out gain is the
honest number: success = it stays clearly above 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bench import HOLDOUT_SEEDS, ROOT, SELECT_SEEDS, evaluate

REFERENCE = "olympics.events.long_jump.baselines.reference_policy:ReferencePolicy"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed-policy", default="policies/seed_policy.py")
    p.add_argument("--best", default=None, help="run folder name in runs/ (default: the newest with best_policy.py)")
    p.add_argument("--reference", action="store_true")
    args = p.parse_args()

    runs = sorted((ROOT / "runs").glob("*/best_policy.py"), key=lambda f: f.stat().st_mtime)
    best = ROOT / "runs" / args.best / "best_policy.py" if args.best else (runs[-1] if runs else None)
    if best is None or not best.exists():
        raise SystemExit("No best_policy.py found: run improve.py or gepa_optimize.py first.")

    rows = [("seed", args.seed_policy), ("winner", best)] + ([("reference", REFERENCE)] if args.reference else [])
    out = [f"Winner: `{best.relative_to(ROOT)}`", "",
           "| Controller | Selection mean pts | Valid | Held-out mean pts | Valid | Held-out worst seed |",
           "|---|---|---|---|---|---|"]
    res = {}
    for label, pol in rows:
        s, h = evaluate(pol, SELECT_SEEDS), evaluate(pol, HOLDOUT_SEEDS)
        res[label] = (s, h)
        out.append(f"| {label} | {s['mean_points']:.1f} | {s['valid']}/5 | {h['mean_points']:.1f} | "
                   f"{h['valid']}/5 | {h['min_points']:.1f} |")
    (s0, h0), (s1, h1) = res["seed"], res["winner"]
    gain_sel, gain_hold = s1["mean_points"] - s0["mean_points"], h1["mean_points"] - h0["mean_points"]
    out += ["", f"Gain on selection seeds: {gain_sel:+.1f} pts. Gain on held-out seeds: {gain_hold:+.1f} pts.",
            f"Selection bias (how much of the gain did not carry over): {gain_sel - gain_hold:+.1f} pts."]
    text = "\n".join(out)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "compare.md").write_text(text + "\n")
    print("\nSaved results/compare.md")


if __name__ == "__main__":
    main()
