# 05 · Learned model router with Grad `RouterRecipe`

Train a small **router** that decides, per prompt, whether a cheap model is good enough or the request
needs the expensive one, and check the **quality vs. cost** trade-off against simple baselines on prompts the
router never saw.

- **Tool:** [Grad](https://github.com/Gradiated/grad) (`grad-sdk` **0.7.0**, MIT, beta) and its
  [`RouterRecipe`](https://gradiated.com/docs/training/recipes/router/). The router is a frozen
  `qwen/qwen3.5-2b` cut after layer 12 plus a small MLP head that predicts each candidate's success; it
  routes to the cheapest candidate predicted to stay within `max_quality_drop` of the fallback.
- **Data:** synthetic only. First Grad's own sample (`examples/support_traces.jsonl`, 96 records), then a
  generated meal-logging dataset (400 prompts x 2 models) whose "which model succeeds" rule is known, so you
  can see whether the router learned it. **Never push real traces or company data.**
- **Time:** 2–4 hours. **Hardware:** a laptop. Training runs on Gradiated Cloud (billed, capped with
  `max_cost_usd`) or on a local `grad local` server.

## Files

| File | What it does | Needs |
|---|---|---|
| `fetch_sample.py` | Downloads Grad's `support_traces.jsonl` at the v0.7.0 commit and checks its SHA-256. | stdlib |
| `make_data.py` | Writes `data/meal_router_traces.jsonl`: made-up meal logs (easy / medium / hard), one record per (prompt, model) with a `resolved` score and `cost_usd`. Seeded. | stdlib |
| `baselines.py` | `data`: "always cheap", "always strong", oracle and the hidden rule on a dataset, plus a fold-size check. `compare`: the trained router vs the same baselines on the run's report fold, and the success metric. | stdlib |
| `train_router.py` | Pushes a dataset, prints the $0 plan; with `--run` trains under a cost cap and saves `plan.json`, `eval_report.json` and `examples.json` to `results/<name>/`. | `grad-sdk` |
| `tests/test_cpu.py` | 10 CPU tests: record shape, unique prompts, seeded rule, hand-computed baselines, bad and malicious records, `compare` on fake examples, the fold-size warning. | stdlib |
| `.env.example` | `GRADIATED_API_KEY` (and an optional base URL). Copy to `.env`. | |

Outputs go to `data/` and `results/` (git-ignored).

### The synthetic meal dataset

| Difficulty | Example prompt | P(resolved) cheap `qwen3-8b` | P(resolved) strong `qwen3-32b` | Share |
|---|---|---|---|---|
| easy | `Track 1 plain bagel as a snack.` | 0.95 | 0.97 | 40% |
| medium | `Log 1 can of cola (330 ml), 125 g of cooked pasta and 1 orange late at night.` | 0.90 | 0.92 | 35% |
| hard | `Track a few bites of grandma's apple pie ... Oh, and I added a bit of cheese on top, not sure how much.` | 0.30 | 0.85 | 25% |

Prices are $0.0004 and $0.0032 per request (the same 8x gap as Grad's sample). The router only sees the
messages; `metadata.difficulty` is there for your own analysis. With the default seed:

| Strategy (all 400 prompts) | Quality | Cost / request | Savings vs strong |
|---|---|---|---|
| always cheap | 0.757 | $0.00040 | 88% |
| always strong (the fallback) | 0.917 | $0.00320 | 0% |
| hidden rule: hard → strong | 0.905 | $0.00118 | 63% |
| oracle (per-prompt hindsight) | 0.968 | $0.00099 | 69% |

The oracle beats "always strong" because scores are noisy draws: sometimes the cheap model succeeds where
the strong one failed. No real router can reach it; the hidden rule is the realistic target.

## Steps

### Level 1 · CPU, no account (about 20 minutes)

1. **Get the data and run the tests** (Python 3.11+, nothing to install):
   ```bash
   cd 05-grad-model-router
   python3 -m unittest discover -s tests -v
   python3 fetch_sample.py
   python3 make_data.py
   ```
2. **Look at the baselines before training anything.** This is what the router has to beat:
   ```bash
   python3 baselines.py data data/support_traces.jsonl
   python3 baselines.py data data/meal_router_traces.jsonl
   ```
   On the sample you will see the fold-size warning (48 prompts → about 3 per held-out fold). Read a few
   records of each file and decide which words a router *could* use to tell hard prompts from easy ones.

### Level 2 · train with Grad

3. **Install and authenticate** (needs [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv sync
   cp .env.example .env   # paste a key from the Gradiated console or `grad keys create`
   ```
   The `grad` CLI is a separate binary (`brew install gradiated/tap/grad` or a
   [release archive](https://github.com/Gradiated/grad/releases)); `grad login` (`--device` over SSH) also
   works instead of the key. **Free alternative:** run `grad local --device cpu` in another terminal and
   set `GRADIATED_PROFILE=local` (see "Run a local queue and dashboard" in Grad's README). Untested here,
   and encoding prompts with the 2B backbone on a CPU will be slow.
4. **Plan the sample run ($0):**
   ```bash
   uv run python train_router.py --data data/support_traces.jsonl --dataset support-sample --name support-router
   ```
   Read `estimated_cost_usd`, `router_summary` and the warnings. Expect the "folds are small" warning.
5. **Train it under a cap** (the default cap is $5; the plan shows the real estimate):
   ```bash
   uv run python train_router.py --data data/support_traces.jsonl --dataset support-sample --name support-router --run
   ```
   This is the smoke test: it proves the pipeline works, not that the router is good (too few prompts).
6. **Train on the meal dataset** and compare with the baselines on the report fold:
   ```bash
   uv run python train_router.py --data data/meal_router_traces.jsonl --dataset meal-router-v1 --name meal-router
   uv run python train_router.py --data data/meal_router_traces.jsonl --dataset meal-router-v1 --name meal-router --run
   python3 baselines.py compare results/meal-router/examples.json --data data/meal_router_traces.jsonl
   ```
   `train_router.py` holds out 30% of prompts by default (`--eval-fraction`, max 0.5), so 400 prompts give
   about 60 per fold. Grad's own default for routers is 15%.
7. **Push the router** (optional): lower `--max-quality-drop` to 0.0 and raise it to 0.05 (new `--name`
   each time) and watch how `offload_rate` and `cost_savings_pct` move along `pareto_curve`. Then make the
   task harder for the router in `make_data.py` (for example, hard meals that look like easy ones) and
   see where it breaks.

## What to look at

- `eval_report.json` → `pareto_summary`: `offload_rate`, `cost_savings_pct`, `quality_drop` and its
  `quality_drop_ci95`. A wide CI means the report fold is too small to conclude anything.
- `eval_report.json` → `baselines` has `fallback`, `router` and `oracle`, but **not "always cheap"**:
  `baselines.py compare` adds it.
- `baselines.py compare` → "routed to each model, by difficulty": a good router sends most `hard` meals to
  the strong model and most `easy` ones to the cheap model.
- `examples.json`: each held-out prompt with `probabilities`, `pick`, `oracle`, `quality_kept`. Read the
  ones where `quality_kept` is false.

## Success metric

On the report fold (prompts never used for any choice during training), all three:

1. The router's quality is clearly above "always cheap".
2. Its quality drop vs the fallback ("always strong") is within `max_quality_drop` (0.02 by default).
3. It cuts the mean cost per request by **at least 30%** vs the fallback (the hidden rule reaches about 63%).

`baselines.py compare` prints a checkbox for each one.

## Warnings

- **Do not split rows by hand.** Each prompt has one record per model, so a random 20% of *rows* puts half
  of a prompt in training and half in the test. Grad already splits by prompt group (or `session_id`) and
  divides the held-out part into a *selection* fold (early stopping, threshold) and a *report* fold (the
  numbers you read). Use those report numbers.
- **Small data, noisy numbers.** Grad's planner warns below 30 prompts per fold. The 96-record sample has 48
  prompts: fine as a smoke test, useless as evidence.
- **Synthetic labels teach a synthetic rule.** The meal scores come from a seeded probability table, not
  from real models. The router learns to recognise the rule, which is the point of the exercise. For real
  labels, `RouterRecipe(rubric=Judge(...), models=[...])` replays your prompts against the candidates and
  judges them, billed as an extra labeling eval (not scaffolded here).
- **`datasets.push` appends.** Pushing the same file twice duplicates every record. `train_router.py` reuses
  an existing dataset unless you pass `--append`; use a new `--dataset` name for a changed file.
- **The router is not a LoRA.** It ships as a `router_bundle` (frozen backbone + head), used through
  `client.router(name).select(messages)` after `grad deploy`, not with `vllm --enable-lora`.
- **Beta software.** Grad says APIs and recipes may change between releases. Everything here was checked
  against `grad-sdk` 0.7.0 (0.7.1 on 2026-12-19 only changed server metrics).
- **Costs are not verified here.** No run was launched while scaffolding. Always read the plan first and
  keep `--max-cost-usd` low.

## What was verified when scaffolding

- Ran: the 10 CPU tests, `fetch_sample.py` (checksum ok), `make_data.py`, `baselines.py data` on both
  files, `uv lock` / `uv sync`, and in that environment the real `RouterRecipe`, `splits.BySession` and the
  request body the SDK builds for `runs.plan`. `train_router.py` stops cleanly without a key.
- Read in the source (v0.7.0 wheel and the trainer at the same commit): record shape (`metadata.model`,
  `scores`, `metrics.cost_usd`), prompt grouping, the two held-out folds, the fold-size warning, the
  `eval_report` and example fields.
- Not run: anything that needs a Gradiated account or a `grad local` server (push, plan, training,
  `compare` on real output).

## References

- Grad repo: <https://github.com/Gradiated/grad> (README "Train a router from local traces")
- `RouterRecipe` docs: <https://gradiated.com/docs/training/recipes/router/>
- Grad training docs: <https://gradiated.com/docs/training/>
- Run report fields: [`docs/RUN_REPORTS.md`](https://github.com/Gradiated/grad/blob/v0.7.0/docs/RUN_REPORTS.md)
- Routing provider requests: [`docs/ROUTER_PROVIDER_INPUTS.md`](https://github.com/Gradiated/grad/blob/v0.7.0/docs/ROUTER_PROVIDER_INPUTS.md)
