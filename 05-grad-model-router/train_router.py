"""Push traces to Grad, plan a RouterRecipe run at $0, and (with --run) train it under a hard cost cap.

    python train_router.py --data data/support_traces.jsonl --dataset support-sample --name support-router
    python train_router.py --data data/support_traces.jsonl --dataset support-sample --name support-router --run

Without --run it only plans (free): resolved config, warnings, router data health and estimated cost.
With --run it creates the run with `max_cost_usd`, waits, and saves to results/<name>/:
plan.json, eval_report.json and examples.json (held-out examples with the router's picks).

Needs grad-sdk 0.7.0 and GRADIATED_API_KEY (or `grad login`). API read from the grad-sdk 0.7.0 wheel:
client.datasets.push / .get, client.runs.plan / .create(..., split=, max_cost_usd=), Run.wait(),
run.eval_report, run.examples(), grad.splits.BySession, grad.recipes.RouterRecipe.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader (KEY=value lines) so the key never has to be typed on the command line."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)


def to_json(obj):
    """API objects keep the server's JSON in `.raw`; AttrDicts are plain dicts."""
    raw = getattr(obj, "raw", None)
    return raw if isinstance(raw, dict) else obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="JSONL from fetch_sample.py or make_data.py")
    ap.add_argument("--dataset", required=True, help="Grad dataset name (a slug), e.g. meal-router-v1")
    ap.add_argument("--name", required=True, help="run name (a slug), e.g. meal-router")
    ap.add_argument("--rubric", default="resolved", help="score name already on the records")
    ap.add_argument("--max-quality-drop", type=float, default=0.02, help="Grad default 0.02, allowed 0-0.5")
    ap.add_argument("--eval-fraction", type=float, default=0.30, help="held-out share (by session), max 0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-cost-usd", type=float, default=5.0, help="hard cap for --run (default 5)")
    ap.add_argument("--append", action="store_true", help="push into an existing dataset (adds a version)")
    ap.add_argument("--run", action="store_true", help="actually train (billed); default is plan only")
    args = ap.parse_args()

    load_dotenv()
    from grad import Grad, NotFoundError, splits
    from grad.recipes import RouterRecipe

    client = Grad()
    try:
        dataset = client.datasets.get(args.dataset)
        if args.append:
            dataset = client.datasets.push(args.dataset, str(args.data))
            print(f"appended {args.data} to existing dataset {args.dataset}")
        else:
            # push() appends: pushing the same file twice would duplicate every record.
            print(f"dataset {args.dataset} exists; using it as is (pass --append to add {args.data} to it)")
    except NotFoundError:
        dataset = client.datasets.push(args.dataset, str(args.data))
        print(f"pushed {args.data} as dataset {args.dataset}")

    recipe = RouterRecipe(rubric=args.rubric, max_quality_drop=args.max_quality_drop)
    split = splits.BySession(args.eval_fraction, seed=args.seed)
    out = Path("results") / args.name
    out.mkdir(parents=True, exist_ok=True)

    plan = client.runs.plan(dataset=dataset, name=args.name, recipe=recipe, split=split, max_cost_usd=args.max_cost_usd)
    print(plan)
    (out / "plan.json").write_text(json.dumps(to_json(plan), indent=2, default=str), encoding="utf-8")
    if plan.warnings:
        print("\nplan warnings:\n- " + "\n- ".join(plan.warnings))
    print(f"\nestimated cost: ${plan.estimated_cost_usd:.4f} (cap ${args.max_cost_usd:.2f})")
    if not args.run:
        print("plan only. Re-run with --run to train.")
        return
    if plan.estimated_cost_usd > args.max_cost_usd:
        raise SystemExit("estimated cost is above --max-cost-usd; not starting the run")

    run = client.runs.create(
        dataset=dataset, name=args.name, recipe=recipe, split=split, max_cost_usd=args.max_cost_usd
    ).wait()
    print(f"run {run.id}: {run.status}, cost ${run.cost_usd:.4f}")
    report = to_json(run.eval_report) if run.eval_report is not None else None
    (out / "eval_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    examples = [to_json(e) for e in run.examples()]
    (out / "examples.json").write_text(json.dumps(examples, indent=2, default=str), encoding="utf-8")
    summary = (report or {}).get("pareto_summary")
    print("pareto_summary:", json.dumps(summary, indent=2, default=str))
    print(f"saved plan.json, eval_report.json and examples.json ({len(examples)} examples) to {out}/")


if __name__ == "__main__":
    main()
