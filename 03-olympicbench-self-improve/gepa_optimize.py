"""Optional: the same search with GEPA's optimize_anything instead of the hand-written loop.

The candidate is the whole policy.py text. One metric call = one seed evaluated (about 1 s on a laptop CPU).

    python gepa_optimize.py --budget 150
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import gepa.optimize_anything as oa
from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

import llm
from bench import ROOT, SELECT_SEEDS, check_policy_source, evaluate, feedback_text
from improve import SDK_NOTES, scoring_text, task_text

OBJECTIVE = ("Improve this Python controller (policy.py) for the OlympicBench long jump of a simulated Unitree G1 "
             "humanoid so that it jumps farther, legally, on every seed. Return the complete file.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="policies/seed_policy.py")
    p.add_argument("--budget", type=int, default=150, help="max_metric_calls: seeds evaluated in total")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    llm.load_env()
    model = llm.model_name()
    # A LiteLLM name goes straight to GEPA; the claude CLI goes in as a callable (GEPA's LanguageModel protocol).
    reflection_lm = llm.complete if model.startswith("claude-cli/") else model
    run_dir = ROOT / "runs" / time.strftime("gepa-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    tmp = run_dir / "candidates"
    tmp.mkdir()

    def evaluator(candidate: str, example: dict):
        problems = check_policy_source(candidate)
        if problems:
            oa.log("Rejected before running: " + "; ".join(problems))
            return 0.0
        path = tmp / f"{abs(hash(candidate))}.py"
        path.write_text(candidate)
        res = evaluate(path, (example["seed"],))
        oa.log(feedback_text(res))
        return res["mean_points"]

    seeds = [{"seed": s} for s in SELECT_SEEDS]
    config = GEPAConfig(
        engine=EngineConfig(max_metric_calls=args.budget, run_dir=str(run_dir), max_workers=args.workers),
        reflection=ReflectionConfig(reflection_lm=reflection_lm),
    )
    result = optimize_anything(
        seed_candidate=Path(args.policy).read_text(),
        evaluator=evaluator,
        dataset=seeds,
        valset=seeds,  # selection uses the same 5 seeds; compare.py checks the winner on held-out seeds
        objective=OBJECTIVE,
        background=f"{task_text()}\n\n{scoring_text()}\n\n{SDK_NOTES}",
        config=config,
    )
    (run_dir / "best_policy.py").write_text(result.best_candidate)
    scores = result.val_aggregate_scores
    print(f"Candidates: {len(scores)}. Seed {scores[0]:.1f} -> best {scores[result.best_idx]:.1f} mean pts "
          f"(candidate {result.best_idx}).")
    print(f"Wrote {(run_dir / 'best_policy.py').relative_to(ROOT)}. Next: python compare.py --best {run_dir.name}")


if __name__ == "__main__":
    main()
