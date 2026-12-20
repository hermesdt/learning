"""Simple routing baselines to judge a Grad router against. Standard library only.

    python3 baselines.py data data/meal_router_traces.jsonl
        Groups records by prompt (like RouterRecipe), prints quality and mean cost per request for
        "always <model>", the oracle and (synthetic data only) the hidden difficulty rule, and checks
        whether the held-out folds will be big enough.

    python3 baselines.py compare results/<run>/examples.json --data data/meal_router_traces.jsonl
        Uses the run's report-fold examples (never used for any choice during training) to compare the
        router's picks with the same baselines on exactly the same prompts, and checks the success metric.

Quality is the mean score in [0, 1]; cost is USD per request from `metrics.cost_usd`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROUTER_MIN_FOLD = 30  # Grad's planner warns below 30 prompt groups per held-out fold (core/src/router.rs).


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: not valid JSON ({e.msg})") from None
    return rows


def prompt_messages(rec: dict) -> list[dict]:
    """The conversation up to (not including) the trailing assistant turns."""
    msgs = list(rec.get("messages") or [])
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    return msgs


def prompt_key(rec: dict) -> str:
    if rec.get("group_id") is not None:
        return str(rec["group_id"])
    canonical = json.dumps(prompt_messages(rec), sort_keys=True, ensure_ascii=False)
    return "prompt:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _score(value) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0:
        return float(value)
    return None


def group_records(records: list[dict], rubric: str = "resolved") -> tuple[list[dict], dict[str, float]]:
    """Return (prompt groups with per-model scores, mean cost per model). Skips unusable records."""
    groups: dict[str, dict] = {}
    costs: dict[str, list[float]] = {}
    for rec in records:
        model = (rec.get("metadata") or {}).get("model")
        if not isinstance(model, str) or not prompt_messages(rec):
            continue
        score = _score((rec.get("scores") or {}).get(rubric))
        if score is None:
            continue
        g = groups.setdefault(prompt_key(rec), {"ids": [], "difficulty": None, "scores": {}})
        g["ids"].append(rec.get("id"))
        g["difficulty"] = g["difficulty"] or (rec.get("metadata") or {}).get("difficulty")
        g["scores"].setdefault(model, []).append(score)
        cost = (rec.get("metrics") or {}).get("cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
            costs.setdefault(model, []).append(float(cost))
    out = [{**g, "scores": {m: sum(v) / len(v) for m, v in g["scores"].items()}} for g in groups.values()]
    return out, {m: sum(v) / len(v) for m, v in costs.items()}


def complete(groups: list[dict], models: list[str]) -> list[dict]:
    return [g for g in groups if all(m in g["scores"] for m in models)]


def evaluate(groups: list[dict], costs: dict[str, float], pick) -> tuple[float, float | None]:
    """Mean quality and mean cost when `pick(group)` chooses the model for each prompt."""
    if not groups:
        return float("nan"), None
    chosen = [pick(g) for g in groups]
    quality = sum(g["scores"][m] for g, m in zip(groups, chosen)) / len(groups)
    cost = sum(costs[m] for m in chosen) / len(groups) if all(m in costs for m in chosen) else None
    return quality, cost


def oracle_pick(models_by_cost: list[str], fallback: str):
    """Grad's oracle: the cheapest candidate scoring at least the fallback's score."""

    def pick(g: dict) -> str:
        return next(m for m in models_by_cost if g["scores"][m] >= g["scores"][fallback])

    return pick


def table(rows: list[tuple[str, float, float | None]], ref_cost: float | None) -> str:
    lines = [f"{'strategy':<28}{'quality':>9}{'cost/req':>12}{'savings':>10}", "-" * 59]
    for name, q, c in rows:
        cost = f"{c:.5f}" if c is not None else "n/a"
        save = f"{1 - c / ref_cost:.0%}" if (c is not None and ref_cost) else "n/a"
        lines.append(f"{name:<28}{q:>9.3f}{cost:>12}{save:>10}")
    return "\n".join(lines)


def baseline_rows(groups: list[dict], costs: dict[str, float], fallback: str) -> list[tuple[str, float, float | None]]:
    models = sorted(groups[0]["scores"], key=lambda m: (costs.get(m, math.inf), m))  # cheapest first
    rows = [(f"always {m}", *evaluate(groups, costs, lambda g, m=m: m)) for m in models]
    rows.append(("oracle (upper bound)", *evaluate(groups, costs, oracle_pick(models, fallback))))
    if all(g.get("difficulty") for g in groups) and len(models) == 2:
        cheap, strong = models
        rule = lambda g: strong if g["difficulty"] == "hard" else cheap  # noqa: E731
        rows.append(("hidden rule (hard->strong)", *evaluate(groups, costs, rule)))
    return rows


def best_model(groups: list[dict], models: list[str], costs: dict[str, float]) -> str:
    """Grad's default fallback: the best-scoring candidate (cheapest on ties)."""
    return max(models, key=lambda m: (sum(g["scores"][m] for g in groups), -costs.get(m, 0.0)))


def cmd_data(args) -> None:
    groups, costs = group_records(load_jsonl(args.path), args.rubric)
    models = sorted({m for g in groups for m in g["scores"]})
    if len(models) < 2:
        raise SystemExit(f"need scores for at least two models, found {models}")
    full = complete(groups, models)
    fallback = args.fallback or best_model(full, models, costs)
    print(f"{len(groups)} prompts, {len(full)} scored by every model {models}; fallback = {fallback}")
    by_diff: dict[str, int] = {}
    for g in full:
        by_diff[g["difficulty"] or "-"] = by_diff.get(g["difficulty"] or "-", 0) + 1
    if any(k != "-" for k in by_diff):
        print(f"difficulty mix: {by_diff}")
    print()
    print(table(baseline_rows(full, costs, fallback), costs.get(fallback)))
    held_out = round(len(full) * args.eval_fraction)
    per_fold = held_out // 2
    print(f"\nwith eval_fraction={args.eval_fraction}: ~{held_out} held-out prompts, ~{per_fold} per fold (selection, report)")
    if per_fold < ROUTER_MIN_FOLD:
        need = math.ceil(2 * ROUTER_MIN_FOLD / args.eval_fraction)
        print(
            f"WARNING: below Grad's recommended {ROUTER_MIN_FOLD} prompts per fold. The report numbers will be noisy. "
            f"Use >= {need} prompts at this fraction, or raise --eval-fraction (max 0.5)."
        )


def cmd_compare(args) -> None:
    examples = json.loads(args.examples.read_text(encoding="utf-8"))
    report = [e for e in examples if e.get("fold") == "report" and e.get("router")]
    if not report:
        raise SystemExit("no report-fold router examples in that file")
    groups, costs = group_records(load_jsonl(args.data), args.rubric)
    difficulty = {i: g["difficulty"] for g in groups for i in g["ids"]}
    models = sorted(costs, key=costs.get)
    rows = []
    for e in report:
        r = e["router"]
        scores = {m: float(v) for m, v in (r.get("scores") or {}).items()}
        if not all(m in scores for m in models):
            continue
        rows.append({"scores": scores, "pick": r["pick"], "difficulty": difficulty.get(e.get("record_id"))})
    if not rows:
        raise SystemExit("no report examples scored by every candidate; check --data matches the run's dataset")
    fallback = args.fallback or best_model(rows, models, costs)
    ref = costs.get(fallback)
    out = baseline_rows(rows, costs, fallback)
    router_q, router_c = evaluate(rows, costs, lambda g: g["pick"])
    out.insert(len(models), ("trained router", router_q, router_c))
    print(f"report fold: {len(rows)} prompts; fallback = {fallback}\n")
    print(table(out, ref))

    print("\nrouted to each model, by difficulty:")
    for d in sorted({r["difficulty"] for r in rows if r["difficulty"]}):
        sub = [r for r in rows if r["difficulty"] == d]
        share = {m: sum(r["pick"] == m for r in sub) / len(sub) for m in models}
        q = sum(r["scores"][r["pick"]] for r in sub) / len(sub)
        print(f"  {d:<8} n={len(sub):<4} " + "  ".join(f"{m}: {s:.0%}" for m, s in share.items()) + f"  quality {q:.3f}")

    cheap_q = next(q for name, q, _ in out if name == f"always {models[0]}")
    fallback_q = next(q for name, q, _ in out if name == f"always {fallback}")
    savings = 1 - router_c / ref if (router_c is not None and ref) else None
    checks = [
        ("beats always-cheap on quality", router_q > cheap_q),
        (f"quality drop vs fallback <= {args.max_quality_drop}", fallback_q - router_q <= args.max_quality_drop),
        (f"cost savings vs fallback >= {args.min_savings:.0%}", savings is not None and savings >= args.min_savings),
    ]
    print("\nsuccess metric:")
    for name, ok in checks:
        print(f"  [{'x' if ok else ' '}] {name}")
    if len(rows) < ROUTER_MIN_FOLD:
        print(f"  note: only {len(rows)} report prompts (< {ROUTER_MIN_FOLD}); treat these numbers as noisy")


def main() -> None:
    ap = argparse.ArgumentParser(description="Routing baselines for Grad RouterRecipe runs")
    ap.add_argument("--rubric", default="resolved", help="score name on the records (default: resolved)")
    ap.add_argument("--fallback", help="fallback model (default: the best-scoring one, like Grad)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="baselines over the whole dataset and a fold-size check")
    d.add_argument("path", type=Path)
    d.add_argument("--eval-fraction", type=float, default=0.15, help="Grad's router default is 0.15")
    c = sub.add_parser("compare", help="router vs baselines on the run's report fold")
    c.add_argument("examples", type=Path, help="examples.json written by train_router.py")
    c.add_argument("--data", type=Path, required=True, help="the JSONL you pushed (for prices and difficulty)")
    c.add_argument("--max-quality-drop", type=float, default=0.02)
    c.add_argument("--min-savings", type=float, default=0.30)
    args = ap.parse_args()
    if args.cmd == "data" and not 0.0 < args.eval_fraction <= 0.5:
        ap.error("--eval-fraction must be in (0, 0.5]")
    {"data": cmd_data, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
