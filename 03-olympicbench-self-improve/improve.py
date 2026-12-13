"""Self-improvement loop: the LLM reads the score and the log, rewrites the controller, and a gate decides.

    python improve.py                      # 6 rounds from policies/seed_policy.py, gate "all-seeds"
    python improve.py --rounds 8 --gate mean
    python improve.py --dry-run            # build and print the first prompt, call no LLM

Each round: prompt -> new policy.py -> static check -> eval on the 5 selection seeds -> gate -> accept/reject.
Everything is saved in runs/improve-<time>/ (prompt, reply, policy, eval, and log.jsonl).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from importlib import resources
from pathlib import Path

import llm
from bench import (EVENT, MIN_VALID, POLICY_CLASS, ROOT, SELECT_SEEDS, check_policy_source, evaluate,
                   feedback_text, gate, _meta)

SDK_NOTES = """\
Policy API (package `olympics.sdk`, the only OlympicBench module you may import):
- class AthletePolicy: implement `reset(self, meta)` (start of each attempt) and `act(self, obs) -> np.ndarray`.
  `act` is called every 0.02 s and must return 43 joint position targets (rad) within meta["action_low"/"action_high"].
- G1StandingHelper(meta): `.stand_action` (standing pose), `.names` (the 43 actuator names), `.idx(name)`,
  `.set_joints(action, {name: value}) -> new action (clipped)`, `.blend(a, b, alpha) -> clipped mix`.
- obs is a dict of float64 arrays; obs["time"][0] is the time in seconds. See the task text for all keys.
Allowed imports: __future__, math, typing, dataclasses, numpy, olympics.sdk. No files, network, eval/exec,
getattr/setattr or dunder attributes: code that breaks these rules is rejected without being run."""


def task_text() -> str:
    return resources.files(f"olympics.events.{EVENT}").joinpath("instruction.md").read_text()


def scoring_text() -> str:
    m = _meta()
    return (f"Points per seed: 0 m -> 0, {m.bronze_threshold} m -> 400 (bronze), {m.silver_threshold} m -> 650 "
            f"(silver), {m.gold_threshold} m -> 850 (gold), {m.world_record_anchor} m -> 1000, linear in between, "
            f"up to 1200 above. An invalid jump gets at most 350 for partial progress.")


def build_prompt(best_src: str, best_eval: dict, history: list[dict], gate_mode: str) -> str:
    rule = ("its mean points must go up AND no seed may score fewer points than now" if gate_mode == "all-seeds"
            else "its mean points must go up")
    hist = "\n".join(
        f"- round {h['round']}: {'ACCEPTED' if h['accepted'] else 'rejected'} ({h['reason']}). Change: {h['note']}"
        for h in history) or "- none yet"
    return f"""You are improving a controller for a simulated humanoid (Unitree G1) in the OlympicBench long jump.
Your goal: a longer legal jump on every seed. Seed 0 is nominal; other seeds add wind and small pose jitter,
so the controller must be robust, not tuned to one seed.

# Task (from OlympicBench)
{task_text()}

# Scoring
{scoring_text()}
A new controller replaces the current one only if it has at least {MIN_VALID}/5 valid jumps and {rule}.

# {SDK_NOTES}

# Current best controller (policy.py)
```python
{best_src}
```

# Its evaluation on the 5 seeds
{feedback_text(best_eval)}

# Earlier attempts in this run (most recent last)
{hist}

# What to return
First, at most 5 lines: what you change and why, based on the numbers above (for example: the mark is the
REAR-most sand contact, so a backward fall after landing shortens it).
Then the COMPLETE new policy.py in one ```python block. Keep `class {POLICY_CLASS}(AthletePolicy)`.
Make one focused change per round so the effect is measurable."""


def extract(reply: str) -> tuple[str, str]:
    """Return (note, code): the text before the code block, and the last ```python block."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.S)
    code = blocks[-1].strip() + "\n" if blocks else ""
    note = reply.split("```", 1)[0].strip().replace("\n", " ")
    return note[:400], code


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="policies/seed_policy.py", help="starting controller")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--gate", choices=["all-seeds", "mean"], default="all-seeds")
    p.add_argument("--min-delta", type=float, default=1.0, help="minimum gain in mean points to accept")
    p.add_argument("--history", type=int, default=6, help="earlier rounds shown in the prompt")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    llm.load_env()
    run_dir = ROOT / "runs" / time.strftime("improve-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    best_path = run_dir / "round_00" / "policy.py"
    best_path.parent.mkdir()
    shutil.copy(args.policy, best_path)
    best_src = best_path.read_text()
    best = evaluate(best_path, SELECT_SEEDS)
    print(f"Round 0 (seed): {best['mean_points']:.1f} mean pts, {best['valid']}/5 valid. Run dir: {run_dir}")
    history: list[dict] = []
    log = (run_dir / "log.jsonl").open("a")
    log.write(json.dumps({"round": 0, "accepted": True, "mean_points": best["mean_points"],
                          "per_seed": [s["points"] for s in best["per_seed"]]}) + "\n")

    for r in range(1, args.rounds + 1):
        rd = run_dir / f"round_{r:02d}"
        rd.mkdir()
        prompt = build_prompt(best_src, best, history[-args.history:], args.gate)
        (rd / "prompt.md").write_text(prompt)
        if args.dry_run:
            print(prompt)
            print(f"\n[dry run] prompt saved to {rd / 'prompt.md'}")
            return
        t0 = time.time()
        reply = llm.complete(prompt)
        (rd / "reply.md").write_text(reply)
        note, code = extract(reply)
        problems = check_policy_source(code) if code else ["no ```python block in the reply"]
        if problems:
            cand, accepted, reason = None, False, "static check failed: " + "; ".join(problems)
        else:
            (rd / "policy.py").write_text(code)
            cand = evaluate(rd / "policy.py", SELECT_SEEDS)
            (rd / "eval.json").write_text(json.dumps(cand, indent=2))
            accepted, reason = gate(best, cand, args.gate, args.min_delta)
        history.append({"round": r, "accepted": accepted, "reason": reason, "note": note or "(no note)"})
        log.write(json.dumps({"round": r, "accepted": accepted, "reason": reason, "note": note,
                              "mean_points": cand["mean_points"] if cand else None,
                              "per_seed": [s["points"] for s in cand["per_seed"]] if cand else None,
                              "seconds": round(time.time() - t0, 1)}) + "\n")
        log.flush()
        print(f"Round {r}: {'ACCEPTED' if accepted else 'rejected'} - {reason}")
        if accepted:
            best, best_src, best_path = cand, code, rd / "policy.py"

    shutil.copy(best_path, run_dir / "best_policy.py")
    print(f"\nBest: {best_path.relative_to(ROOT)} with {best['mean_points']:.1f} mean pts on the selection seeds.")
    print(f"Copied to {(run_dir / 'best_policy.py').relative_to(ROOT)}. Next: python compare.py")


if __name__ == "__main__":
    main()
