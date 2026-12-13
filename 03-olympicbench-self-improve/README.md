# 03 · Self-improvement loop on OlympicBench (long jump)

A small rehearsal of recursive self-improvement (RSI): an LLM reads a humanoid long-jump controller and its
scores, writes a new version, and a **quality gate** keeps the change only if it really jumps better. Then you
check whether the winner still wins on seeds it never saw.

- **Benchmark:** [OlympicBench](https://github.com/reacher-z/OlympicBench) 1.3.0, event `long_jump`
  (MuJoCo physics, Unitree G1 humanoid, Apache-2.0). Everything is simulated: no datasets, no private data.
- **Time:** 2–4 hours.
- **Hardware:** CPU only. One 5-seed evaluation took about 4.5 s on a 4-core Intel N150 mini PC.
  The only cost is the LLM calls (one prompt is about 8 KB of text plus the reply).

## Files

| File | What it does |
|---|---|
| `policies/seed_policy.py` | Starting controller: crouch, lean, push, land, with named constants. A rewrite of OlympicBench's naive baseline (about 459 points). |
| `bench.py` | Evaluates a controller with the official CLI (`olympics eval --isolated`), caches results, checks the source (import allowlist), and has the gate. |
| `llm.py` | One `complete(prompt)` function: LiteLLM with an API key, or the local `claude` CLI. |
| `improve.py` | The self-improvement loop: prompt → new controller → static check → eval → gate → keep or reject. Logs every round. |
| `gepa_optimize.py` | Optional: the same search with GEPA `optimize_anything` (candidate = the controller source). |
| `compare.py` | Final check: seed vs winner (and the reference with `--reference`) on selection and held-out seeds. |
| `.env.example` | Which model to use and its key. |

Outputs go to `runs/`, `results/` and `.cache/`; all are git-ignored.

## Steps

1. **Install** (needs [uv](https://docs.astral.sh/uv/)):
   ```bash
   cd 03-olympicbench-self-improve
   uv sync
   cp .env.example .env   # set LLM_MODEL and the key of its provider
   ```
2. **Check the simulator.** This runs the built-in null, naive and reference controllers:
   ```bash
   uv run olympics verify --event long_jump
   ```
   Expect roughly: null 0, naive 0.83 m / 503 points, reference 1.99 m / 918 points.
3. **Score the starting controller** on the 5 selection seeds, then on the 5 held-out seeds:
   ```bash
   uv run python bench.py policies/seed_policy.py
   uv run python bench.py policies/seed_policy.py --seeds holdout
   ```
4. **Look at the prompt first** (no LLM call), then run the loop:
   ```bash
   uv run python improve.py --dry-run
   uv run python improve.py --rounds 6
   ```
   Each round is in `runs/improve-<time>/round_NN/` (`prompt.md`, `reply.md`, `policy.py`, `eval.json`), with a
   summary in `log.jsonl` and the winner in `best_policy.py`. If nothing passes the strict gate, try
   `--gate mean`.
5. **Optional: GEPA.** `--budget` is the number of single-seed evaluations in total:
   ```bash
   uv run python gepa_optimize.py --budget 150
   ```
6. **Compare** the newest winner with the start (add `--best <run folder>` to pick one):
   ```bash
   uv run python compare.py --reference
   ```
   This prints a table and writes `results/compare.md`.

### Success criteria

- More event points (mean over seeds) than the starting controller.
- At least 3 of 5 seeds give a valid jump.
- The gain holds on the **held-out** seeds (505–909), not only on the selection seeds (0–404).

## Measured on this machine (before any LLM round)

| Controller | Selection seeds 0–404 (mean / best) | Held-out seeds 505–909 (mean) | Valid |
|---|---|---|---|
| `seed_policy.py` (= naive baseline) | 458.5 / 503 | 443.7 | 5/5 and 5/5 |
| OlympicBench reference (only for scale) | 888.0 / 927 | 891.6 | 5/5 and 5/5 |

Per seed, the starting controller scored 503.0, 434.6, 488.6, 399.9 and 466.4 on seeds 0, 101, 202, 303 and 404.

## Traps to know before you start

- **Points go up to 1200, not 1000.** Bronze 0.60 m = 400, silver 1.15 m = 650, gold 1.65 m = 850, and the world-record
  anchor 2.40 m = 1000; longer jumps go above that. An invalid jump gets at most 350 points of partial credit.
- **`normalized_score` in the CLI output is the best seed**, not the mean. The gate here uses the mean of the
  per-seed points (`mean_points`). Gating on the best seed rewards lucky single jumps.
- **You can choose seeds.** `olympics eval --seeds 0,101,...` works. Seed 0 is the nominal one; the others add
  wind and pose jitter. The held-out seeds 505–909 are this project's choice, not official ones.
- **Winner's curse.** With 5 selection seeds, the best of many candidates looks better than it is. That is why
  `compare.py` shows the gain on held-out seeds and the selection bias (selection gain − held-out gain).
- **"Better on every seed" is strict.** Physics is chaotic: a small change can lose a few points on one seed.
  `--gate all-seeds` (the default) may reject everything; `--gate mean --min-delta 5` is a softer option.
- **The mark is the rear-most sand contact.** Falling backward after landing shortens the jump (on seed 101 the
  feet touched sand at 1.35 m, but the mark was 0.68 m). Landing posture matters as much as the push.
- **The reference controller is in the installed package.** The static check in `bench.py` allows only `math`,
  `typing`, `dataclasses`, `numpy` and `olympics.sdk` imports, so the LLM cannot just import or copy it.
- **The static check is not a sandbox.** It blocks the obvious ways out (`open`, `exec`, `__import__`, dunder
  attributes), but LLM-written code still runs on your machine. Run in a container if that worries you.
- **`OLYMPICS_SEED_SALT`** changes the non-nominal seeds. Leave it unset so your numbers match the ones above.

## What was tested and what was not

- **Ran here:** `olympics verify`, `bench.py` on both seed sets for the starting and the reference controllers,
  the gate (accepts a better one; rejects a worse one, an equal one, one with 2/5 valid jumps, and one with a single
  worse seed), the static check (rejects `os`, relative imports, the reference import, `__import__`, `open`, dunder
  escapes, syntax errors), `improve.py` and `gepa_optimize.py` end to end with a **fake** LLM, and `compare.py`.
- **Not run:** any real LLM round, because no model API key or `claude` CLI was set up on that machine. The
  results of steps 4 and 5 are yours to find.

## Ideas for after the first run

- Give the LLM a video: `olympics eval ... --video-dir runs/videos` and describe what went wrong.
- Let it change the gate's evidence: more seeds per round, or a re-test of the winner before accepting it.
- Compare the loop with plain random search over the timing constants, at the same number of evaluations.

## References

- OlympicBench: [repo](https://github.com/reacher-z/OlympicBench),
  [quickstart](https://github.com/reacher-z/OlympicBench/blob/main/docs/quickstart.md),
  [scoring](https://github.com/reacher-z/OlympicBench/blob/main/docs/SCORING.md),
  [events](https://github.com/reacher-z/OlympicBench/blob/main/docs/events.md).
- GEPA: [repo](https://github.com/gepa-ai/gepa) (`optimize_anything`, version 0.1.4).
- The starting controller rewrites OlympicBench's naive baseline (Apache-2.0).
