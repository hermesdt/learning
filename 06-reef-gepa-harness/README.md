# 06 · Evolve an agent's harness with Reef and GEPA

Put [Reef](https://github.com/Human-Agent-Society/reef) between an agent and its model, get a **receipt** for
each call and link feedback to it. Then let **GEPA** rewrite the agent's `rules.md` from its scored runs on
[Harbor](https://github.com/harbor-framework/harbor) tasks, and check on tasks it never saw whether the new
rules are really better. No GPU and no training: only the text around the model changes.

- **Tool:** Reef (Apache-2.0) at commit `45944bf` (`main`, 2026-12-27), installed from source. The package
  `reef-infra` on PyPI is older than the docs and has no examples.
- **Data:** public or synthetic only. `meals` is a made-up food-diary task with three hidden house rules, so you
  know what GEPA should find. `aime` is a small subset of Reef's official math example.
  **Never use company data or traces.**
- **Time:** 2–4 hours. **Hardware:** a laptop with about 1 GB free for Reef, plus Docker images.
- **You need:** Python 3, [uv](https://docs.astral.sh/uv/) and [git-lfs](https://git-lfs.com/). Level 2 also needs
  Docker and an OpenAI-compatible API key.

## Files

| File | What it does | Needs |
|---|---|---|
| `setup.sh` | Clones Reef at the pinned commit into `vendor/reef` and installs it in its own environment. | uv, git-lfs |
| `serve.sh` | Starts Reef: `receipts fake`, `receipts` or `gepa`. Creates the service token in `data/reef-token`. | setup |
| `fake_upstream.py` | A stand-in for a model provider, so Level 1 costs $0. | stdlib |
| `make_tasks.py` | Writes small train / validation / test splits of `meals` or `aime` to `data/`. | stdlib (`aime`: setup) |
| `meals/` | The scorer of the meal tasks (4 checks of 0.25 each) and the feedback that GEPA reads. | stdlib |
| `config.json` | GEPA settings: what to evolve, minibatch size, budget, seed. | |
| `lab.py` | Drives it all: `receipts`, `budget`, `upload`, `start`, `status`, `rules`, `heldout`. | stdlib |
| `tests/test_cpu.py` | 10 CPU tests: the scorer with good, bad and malicious replies, the feedback, the data, the budget math. | stdlib |
| `.env.example` | Endpoint, key and model. Copy to `.env`. | |

Outputs go to `data/`, `runs/`, `results/` and `vendor/` (git-ignored).

### The hidden rules of `meals`

The agent turns a meal log and a nutrition table into JSON. The task text does not mention these rules, and the
feedback shows only the expected entry and what is wrong, so GEPA has to infer them:

1. kcal of each item is rounded to the nearest 5, and the total is the sum of the rounded values;
2. a vague amount ("a bit of") gets `null` for grams and kcal, and stays out of the total;
3. items go from most to least kcal, with the vague one last.

## Steps

### Level 1 · Receipts, $0 (about 20 minutes)

1. **Test and install:**
   ```bash
   cd 06-reef-gepa-harness
   python3 -m unittest discover -s tests -v
   ./setup.sh
   ```
2. **Start a fake provider and Reef**, each in its own terminal:
   ```bash
   python3 fake_upstream.py
   ./serve.sh receipts fake
   ```
3. **Make one call and report on it:**
   ```bash
   python3 lab.py receipts
   ```
   It sends a chat request, reads the receipt from the `x-reef-agent-record-id` header, posts a score to
   `/reef/report`, and checks in `/reef/scenarios/hello/records` that the report points to that call.
   For a real model, fill in `.env` and use `./serve.sh receipts` (Ollama works too).

### Level 2 · GEPA on Harbor tasks (needs Docker and an API key)

4. **Configure and make the tasks.** Stop the Level 1 server first: both use port 8900.
   ```bash
   cp .env.example .env    # set REEF_UPSTREAM_API_KEY and GEPA_MODEL
   python3 make_tasks.py meals
   python3 lab.py budget meals
   ```
   `budget` prints what the run can cost in agent runs, before you pay for any.
5. **Start the GEPA deployment**, then upload and run from another terminal:
   ```bash
   ./serve.sh gepa
   ```
   ```bash
   python3 lab.py upload meals
   python3 lab.py start meals
   python3 lab.py status meals    # repeat until the state is `finished`
   ```
   To stop early, with the run ID that `status` prints:
   `REEF_TOKEN=$(cat data/reef-token) vendor/reef/.venv/bin/reef recipe stop meals RUN_ID`.
6. **Read what it wrote:**
   ```bash
   python3 lab.py rules meals
   ```
   It saves the first and the serving `rules.md` to `results/meals/` and prints the difference. Which of the three
   hidden rules did it find?
7. **Check on the held-out tasks:**
   ```bash
   python3 lab.py heldout meals         # prints the number of agent runs, starts nothing
   python3 lab.py heldout meals --run
   ```
8. **Optional: the official example.** Use `aime` in place of `meals` in steps 4 to 7. It downloads the problems
   from Hugging Face. For the full published setup, follow Reef's own AIME README.

## What to look at

- `status`: the state, the reason why the run ended, and each round.
- `rules-serving.md`: general rules, or examples copied from the feedback? Copied answers do not generalize.
- `results/meals/heldout.json`: both means, and how many rollouts failed.

## Success metric

1. `lab.py receipts` prints `[x] the report references the call's receipt`.
2. The run ends in state `finished`, and you can read the `rules.md` that serves.
3. The held-out mean of the serving rules is higher than that of the first rules. If no child won, or the held-out
   mean did not move, write that down: an honest "no improvement" also completes the project.

With 20 tasks and 2 rollouts each, a small difference can be noise. Treat it as evidence only if it is large or
repeats with another `--seed` of `make_tasks.py`.

## Warnings

- **A budget of 30–50 does nothing on the official splits.** The first harness is scored on the whole validation
  split before the first iteration, and that counts. With the 45 AIME validation tasks, budgets of 30 and 45 gave
  0 iterations, and 50 gave one iteration but 96 metric calls, because the budget is checked only before an
  iteration. So the validation splits here have 10 tasks: a budget of 60 gives 4 to 9 iterations and at most 75
  agent runs, plus one reflection call per iteration.
- **The validation score is not proof.** GEPA picks the winner on that split, so its score there is optimistic.
  That is why step 7 uses a test split that Reef keeps from the recipe.
- **A better child serves at once**, with no human approval. Fine here, not for a real agent.
- **Use only tasks you trust.** Reef's README says that the reflection prompt includes the texts of the runs
  without a fence, so a hostile task could steer the new rules.
- **On Linux, Reef listens on every network address.** Containers cannot reach it on `127.0.0.1`, so `serve.sh gepa`
  uses `0.0.0.0:8900` (token required). Use a trusted network or a firewall. `serve.sh` also sets
  `--evaluation.agent-host`, which the AIME README does not mention: its default, `host.docker.internal`,
  normally does not resolve in Docker on Linux.
- **A weak model may score 0 on all AIME minibatches**, which gives GEPA little to learn from. Start with `meals`,
  which gives partial scores.
- **Costs are not verified.** Set a spending limit at your provider. One agent run can make several model calls.
- **Reef changes fast.** Keep the pinned commit unless you want to debug an upgrade.

## What was verified when scaffolding

- **Ran:** the 10 CPU tests; `setup.sh`; `make_tasks.py` for both datasets; Level 1 against a real Reef with the fake
  provider; `upload` for both datasets and `start` on the real GEPA deployment, up to the point where Harbor
  asks for Docker; and Reef's own GEPA tests at this commit (74 passed).
- **Simulated:** a full search with the real recipe, this `config.json`, the meal tasks and the meal feedback, inside
  Reef's test harness. The model's answers, the new rules and the scores were scripted. The run finished, and `rules`
  and `heldout` found and compared the right versions. This proves the wiring, not that GEPA improves anything.
- **Not run:** agent runs in Docker (no Docker access on the machine used), any call to a real model, and so the
  real cost, duration and improvement. The Linux network settings come from reading the source.

## References

- Reef: <https://github.com/Human-Agent-Society/reef>
- [Quickstart](https://github.com/Human-Agent-Society/reef/blob/45944bf8aafd0ef7f2881fc9a96d12233bb58226/docs/getting-started/quickstart.rst)
  and [Evolve your harness](https://github.com/Human-Agent-Society/reef/blob/45944bf8aafd0ef7f2881fc9a96d12233bb58226/docs/user-guide/evolve-your-harness.rst)
- [GEPA recipe](https://github.com/Human-Agent-Society/reef/blob/45944bf8aafd0ef7f2881fc9a96d12233bb58226/recipes/gepa/README.md)
  and its [AIME example](https://github.com/Human-Agent-Society/reef/blob/45944bf8aafd0ef7f2881fc9a96d12233bb58226/recipes/gepa/examples/aime/README.md)
- GEPA paper: <https://arxiv.org/abs/2507.19457>
