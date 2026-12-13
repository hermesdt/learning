"""Optimize the calorie prompt with GEPA's optimize_anything (train = feedback, val = selection).

The test split is never shown to GEPA. Compare on it afterwards with compare.py.

    python optimize.py                 # budget 100 metric calls (one call = one dish evaluated)
    python optimize.py --budget 300
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import mlflow

import gepa.optimize_anything as oa
from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything, TrackingConfig

from common import ROOT, load_env, load_split, reflection_model, score_dish, task_model

OBJECTIVE = (
    "Optimize the instruction prompt of a vision model that estimates the total calories (kcal) of a "
    'dish from one overhead photo. The model must answer only with JSON: {"kcal": number}. '
    "Lower absolute error in kcal is better."
)

BACKGROUND = (
    "Score per dish = -(absolute error in kcal), capped at 1000; an answer without valid JSON scores -1000. "
    "Photos come from Nutrition5k: one cafeteria, the same overhead camera and plates for every dish. "
    "The feedback shows the real ingredients and grams of each training dish: use them to learn general "
    "rules (portion sizes, hidden oil and sauces, dense foods), not to memorize specific dishes, because the "
    "prompt is judged on dishes it has never seen."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed-prompt", default="prompts/seed_prompt.txt")
    p.add_argument("--budget", type=int, default=100, help="max_metric_calls: dishes evaluated in total")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-images", action="store_true", help="do not show the dish photos to the reflection model")
    args = p.parse_args()

    load_env()
    model = task_model()
    train, val = load_split("train"), load_split("val")
    seed = Path(args.seed_prompt).read_text()

    def evaluator(candidate: str, example: dict):
        r = score_dish(candidate, example, model)
        pred = f"{r['pred']:.0f}" if r["valid"] else "INVALID"
        oa.log(f"Dish {r['dish_id']}: real {r['kcal']:.0f} kcal, predicted {pred}, abs error {r['abs_err']:.0f}")
        if not r["valid"]:
            oa.log(f"Raw model answer (not valid JSON): {r['raw'][:300]!r}")
        side_info = {
            "Real ingredients": ", ".join(f"{i['name']} {i['grams']:g} g" for i in example["ingredients"]),
            "Real total mass (g)": example["mass_g"],
        }
        if not args.no_images:
            side_info["Dish photo"] = oa.Image(path=str(ROOT / example["image"]))
        return -r["abs_err"], side_info

    run_dir = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    config = GEPAConfig(
        engine=EngineConfig(max_metric_calls=args.budget, run_dir=str(run_dir), max_workers=args.workers),
        reflection=ReflectionConfig(reflection_lm=reflection_model()),
        tracking=TrackingConfig(use_mlflow=True)
    )
    print(f"Task model {model}, reflection model {reflection_model()}, budget {args.budget}, run dir {run_dir}")


    with mlflow.start_run():
        result = optimize_anything(
            seed_candidate=seed,
            evaluator=evaluator,
            dataset=train,
            valset=val,
            objective=OBJECTIVE,
            background=BACKGROUND,
            config=config,
        )

    best = result.best_candidate
    (ROOT / "prompts" / "optimized_prompt.txt").write_text(best)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "best_prompt.txt").write_text(best)
    scores = result.val_aggregate_scores
    print(f"Candidates found: {len(scores)}")
    print(f"Val MAE seed (candidate 0): {-scores[0]:.1f} kcal")
    print(f"Val MAE best (candidate {result.best_idx}): {-scores[result.best_idx]:.1f} kcal")
    print("Wrote prompts/optimized_prompt.txt. Next: python compare.py")


if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    main()
