"""Evaluate a long_jump policy with the OlympicBench CLI, check LLM-written code, and gate a candidate.

    python bench.py policies/seed_policy.py                  # selection seeds (OlympicBench's 5 eval seeds)
    python bench.py policies/seed_policy.py --seeds holdout  # the 5 held-out seeds
    python bench.py runs/<run>/best_policy.py --seeds 0,7,42
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
EVENT = "long_jump"
POLICY_CLASS = "SubmittedPolicy"

# OlympicBench's own eval seeds for this event (seed 0 is nominal, the others add wind and pose jitter).
# The loop picks its winners on these.
SELECT_SEEDS = (0, 101, 202, 303, 404)
# Never shown to the loop or to GEPA: only compare.py uses them, to measure the selection bias.
HOLDOUT_SEEDS = (505, 606, 707, 808, 909)
MIN_VALID = 3  # a candidate needs at least 3 valid jumps out of 5
CACHE_DIR = ROOT / ".cache" / "evals"

# What LLM-written policy code may import. Everything else is rejected before it runs: no file or network
# access, and no `olympics.events` or `olympics.core` (the reference policy and the simulator live there).
ALLOWED_IMPORTS = {"__future__", "math", "typing", "dataclasses", "numpy", "olympics.sdk"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input",
                "breakpoint", "setattr", "delattr", "getattr"}


# ---------- static check of LLM-written code ----------

def check_policy_source(src: str) -> list[str]:
    """Return the problems that make `src` unsafe or unusable as a policy file (empty list = OK)."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] if node.level == 0 else ["<relative import>"]
        else:
            mods = []
        for mod in mods:
            if mod not in ALLOWED_IMPORTS and mod.split(".")[0] not in {"numpy"}:
                problems.append(f"import of '{mod}' is not allowed (allowed: {', '.join(sorted(ALLOWED_IMPORTS))})")
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"use of '{node.id}' is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr != "__init__":
            problems.append(f"dunder attribute '{node.attr}' is not allowed")
    if not any(isinstance(n, ast.ClassDef) and n.name == POLICY_CLASS for n in tree.body):
        problems.append(f"the file must define class {POLICY_CLASS}(AthletePolicy)")
    return sorted(set(problems))


# ---------- evaluation ----------

def parse_seeds(text: str) -> tuple[int, ...]:
    if text == "select":
        return SELECT_SEEDS
    if text == "holdout":
        return HOLDOUT_SEEDS
    return tuple(int(s) for s in text.split(","))


def policy_spec(policy: str | Path) -> str:
    """A .py file becomes `<abs path>:SubmittedPolicy`; `module:Class` specs pass through."""
    p = Path(policy)
    if p.suffix == ".py" and ":" not in str(policy):
        return f"{p.resolve()}:{POLICY_CLASS}"
    return str(policy)


@cache
def _meta():
    from olympics.core.registry import discover_events

    return discover_events()[EVENT].META


def seed_points(attempt: dict[str, Any]) -> float:
    """Olympics points of one attempt, computed exactly as OlympicBench's aggregate does."""
    from olympics.core.scoring import compute_normalized_score

    if not attempt.get("integrity_ok", True):
        return 0.0
    return round(compute_normalized_score(attempt["raw_score"], _meta(), valid=attempt["valid"],
                                          partial_progress=attempt.get("partial_progress", 0.0)), 2)


def evaluate(policy: str | Path, seeds: tuple[int, ...] = SELECT_SEEDS, timeout_s: int = 600) -> dict[str, Any]:
    """Run `olympics eval --isolated` on `seeds` and summarize it. Results are cached by file content."""
    spec = policy_spec(policy)
    target = Path(spec.rsplit(":", 1)[0])
    content = target.read_bytes() if target.exists() else spec.encode()
    key = hashlib.sha256(content + repr(seeds).encode()).hexdigest()[:20]
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return {**json.loads(cache_file.read_text()), "policy": str(policy)}

    cmd = [sys.executable, "-m", "olympics.cli", "eval", "--event", EVENT, "--policy", spec, "--isolated",
           "--seeds", ",".join(map(str, seeds))]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        raw = json.loads(proc.stdout) if proc.returncode == 0 else None
        error = None if raw else f"olympics eval failed (exit {proc.returncode}): {proc.stderr.strip()[-800:]}"
    except subprocess.TimeoutExpired:
        raw, error = None, f"olympics eval timed out after {timeout_s}s"
    except json.JSONDecodeError:
        raw, error = None, f"olympics eval printed no JSON: {proc.stdout[-400:]!r}"

    if raw is None:
        per_seed = [{"seed": s, "valid": False, "raw_m": 0.0, "points": 0.0, "fouls": [], "integrity_errors": [],
                     "metrics": {}} for s in seeds]
        result = {"error": error, "per_seed": per_seed}
    else:
        per_seed = [{
            "seed": a["seed"],
            "valid": bool(a["valid"] and a.get("integrity_ok", True)),
            "raw_m": round(float(a["raw_score"]), 4),
            "points": seed_points(a),
            "fouls": [f"{f['code']}: {f['message']}" for f in a.get("fouls", [])],
            "integrity_errors": a.get("integrity_errors", []),
            "metrics": a.get("metrics", {}),
        } for a in raw["attempts"]]
        # `normalized_score` from the CLI is the BEST seed (the leaderboard number). We gate on the mean.
        result = {"error": None, "per_seed": per_seed, "leaderboard_points": raw["normalized_score"],
                  "medal": raw["medal"]}
    pts = [s["points"] for s in result["per_seed"]]
    result.update(seeds=list(seeds), mean_points=round(sum(pts) / len(pts), 2), min_points=min(pts),
                  valid=sum(s["valid"] for s in result["per_seed"]), total=len(seeds))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result))
    return {**result, "policy": str(policy)}


# ---------- quality gate ----------

def gate(best: dict[str, Any], cand: dict[str, Any], mode: str = "all-seeds", min_delta: float = 1.0) -> tuple[bool, str]:
    """Accept `cand` over `best` only if it is valid enough and better.

    mode "all-seeds": mean points up by more than `min_delta` AND no seed scores fewer points than before.
    mode "mean":      only the mean must go up by more than `min_delta`.
    """
    if cand.get("error"):
        return False, f"evaluation error: {cand['error'][:300]}"
    if cand["valid"] < MIN_VALID:
        return False, f"only {cand['valid']}/{cand['total']} valid jumps (need {MIN_VALID})"
    gain = cand["mean_points"] - best["mean_points"]
    if gain <= min_delta:
        return False, f"mean {cand['mean_points']:.1f} pts vs best {best['mean_points']:.1f} (gain {gain:+.1f} <= {min_delta})"
    if mode == "all-seeds":
        old = {s["seed"]: s["points"] for s in best["per_seed"]}
        worse = [f"seed {s['seed']} {old[s['seed']]:.0f}->{s['points']:.0f}" for s in cand["per_seed"]
                 if s["points"] < old.get(s["seed"], 0.0) - 1e-6]
        if worse:
            return False, f"mean up {gain:+.1f} but worse on {', '.join(worse)}"
    return True, f"accepted: mean {best['mean_points']:.1f} -> {cand['mean_points']:.1f} pts ({gain:+.1f})"


# ---------- text feedback for the LLM and for people ----------

METRIC_KEYS = ("flight_time_s", "max_pelvis_height_m", "first_sand_touch_x_m", "min_sand_touch_x_m",
               "first_landing_time_s")


def feedback_text(result: dict[str, Any]) -> str:
    lines = [f"Mean {result['mean_points']:.1f} pts over {result['total']} seeds, "
             f"{result['valid']}/{result['total']} valid jumps, worst seed {result['min_points']:.1f} pts."]
    if result.get("error"):
        lines.append(f"ERROR: {result['error']}")
    for s in result["per_seed"]:
        status = "VALID" if s["valid"] else "INVALID"
        m = ", ".join(f"{k}={s['metrics'][k]}" for k in METRIC_KEYS if k in s["metrics"])
        lines.append(f"- seed {s['seed']}: {status}, mark {s['raw_m']:.3f} m = {s['points']:.1f} pts. {m}")
        for f in s["fouls"]:
            lines.append(f"    foul {f}")
        for e in s["integrity_errors"]:
            lines.append(f"    integrity error: {e}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", help="policy .py file (class SubmittedPolicy) or a module:Class spec")
    p.add_argument("--seeds", default="select", help="select | holdout | comma-separated seeds")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = p.parse_args()
    if Path(args.policy).suffix == ".py":
        problems = check_policy_source(Path(args.policy).read_text())
        if problems:
            sys.exit("Static check failed:\n- " + "\n- ".join(problems))
    res = evaluate(args.policy, parse_seeds(args.seeds))
    print(json.dumps(res, indent=2) if args.json else feedback_text(res))


if __name__ == "__main__":
    main()
