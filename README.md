# learning

Small hands-on projects to try frameworks, techniques and recent papers. Each folder is a standalone project
with its own README, steps and environment. Datasets, models and results are not committed: each project
ships a script that downloads or generates them.

| # | Project | Topic | Hardware |
|---|---|---|---|
| 01 | [GEPA with food photos](01-gepa-food-calories/) | Optimize a vision prompt with GEPA `optimize_anything` and check it on a held-out test set | Laptop + an LLM API |
| 03 | [OlympicBench self-improvement](03-olympicbench-self-improve/) | An LLM rewrites a humanoid long-jump controller behind a quality gate (an RSI rehearsal), with optional GEPA | CPU + an LLM API |
| 04 | [Single-GPU RLVR starter](04-unsloth-grpo-rlvr/) | GRPO / Dr. GRPO with Unsloth + TRL on a synthetic, exactly checked task: diagnostics for dead groups, length explosion, reward hacking and prompt elicitation | CPU to start, a 24–32 GB GPU to train |
| 05 | [Learned model router with Grad](05-grad-model-router/) | Train a cheap-vs-strong model router with Grad `RouterRecipe` on synthetic traces and judge quality vs. cost against simple baselines on a held-out fold | Laptop + Gradiated Cloud (capped) or `grad local` |
| 06 | [Harness evolution with Reef and GEPA](06-reef-gepa-harness/) | Link feedback to an agent's calls with Reef receipts, let GEPA rewrite its `rules.md` on Harbor tasks with known hidden rules, and check the result on a held-out test set | Laptop; Docker + an LLM API for the GEPA part |
