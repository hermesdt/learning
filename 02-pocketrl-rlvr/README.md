# 02 · PocketRL: cheap RLVR on a single GPU

**What it is:** [PocketRL](https://github.com/dualverse-ai/pocketrl) (Apache-2.0, released 2026-11-27) trains
models with RLVR: reinforcement learning with rewards that are checked automatically. According to its
authors, it trains a 7B model on one RTX 5090 in 7.3 h for $4.71, and uses 84% less persistent memory
(113 GiB → 18 GiB) thanks to two tricks: ActGRA, which compresses the gradient, and 16-bit weights with a
"rounding remainder" instead of 32-bit master weights.

**Goal:** understand PocketRL's RLVR loop with your own task and reward, and measure the memory savings yourself.

**Research verdict:** watch it, or try it if you have a 32 GB GPU. That is why the project comes in levels:

| Level | What you do | Hardware | Approx. time |
|---|---|---|---|
| 0 | Toy run to see the loop | CPU or Mac | minutes |
| 1 | Your Countdown task on 1.5B with your reward | 1 GPU with 32 GB (RTX 5090) or 80 GB (H100) | 1–3 h |
| 2 | Memory: ActGRA vs dense | Same GPU | 30 min |
| 3 | Reproduce the paper's 7B run | 1 RTX 5090 or H100 | 7.3 h per the paper |

The times for levels 1 and 2 are my estimates, not the paper's. Without a GPU, you can rent an RTX 5090 or an
H100 by the hour from a cloud GPU provider.

## What is in the folder

| File | What it does |
|---|---|
| `setup.sh` | Clones PocketRL into `vendor/` (pinned to commit `ab1aa2d`, not committed) and installs it into `.venv`. |
| `make_task.py` | Generates the **Countdown** task: reach a number with + − × ÷ and some given numbers. Every row is solvable. |
| `rewards.py` | Verifiable rewards with PocketRL's interface: `countdown` (1 or 0) and `countdown_shaped` (0.1 when the expression is valid but misses the target). |
| `summarize_run.py` | Summarizes a run's `metrics.jsonl`: reward at the start and end, answer length and time. |
| `memwatch.sh` | Measures the peak GPU memory of a command with `nvidia-smi` (PocketRL's `metrics.jsonl` does not record it). |

## Level 0 · See the loop on CPU

```bash
cd 02-pocketrl-rlvr
./setup.sh cpu               # or: ./setup.sh mac
source .venv/bin/activate
pocketrl train quickstart    # tiny model, 3 updates, addition modulo 4
python summarize_run.py runs/quickstart
```

Read `vendor/pocketrl/pocketrl/trainer.py`: each update samples several answers per question, scores them with
the reward and applies a Dr. GRPO update.

## Level 1 · Your task with your reward

```bash
./setup.sh cuda && source .venv/bin/activate
python make_task.py          # data/countdown_train.jsonl (2000) and data/countdown_test.jsonl (200)

# Before training: how often the base model gets the test set right
pocketrl eval paper-1.5b --gpus 1 --data data/countdown_test.jsonl --reward rewards.py:countdown \
  --samples 4 --max-new-tokens 1024 --output runs/base-eval.jsonl

# Train for 150 updates
pocketrl train paper-1.5b --gpus 1 --data data/countdown_train.jsonl --reward rewards.py:countdown \
  --max-new-tokens 1024 --updates 150 --output runs/countdown-1.5b
python summarize_run.py runs/countdown-1.5b

# After: the same with the trained model
pocketrl eval paper-1.5b --gpus 1 --checkpoint runs/countdown-1.5b --data data/countdown_test.jsonl \
  --reward rewards.py:countdown --samples 4 --max-new-tokens 1024 --output runs/trained-eval.jsonl
```

What to look at:

- `reward` should go up. If `frac_reward_zero_std` stays close to 1, every answer to a question gets the same
  score and there is no signal to learn from: the task is too easy or too hard. Change the difficulty with
  `python make_task.py --numbers 3` (easier) or `--numbers 5` (harder).
- Try `--reward rewards.py:countdown_shaped` and compare: does partial credit speed up learning, or does the
  model settle for valid but wrong expressions?
- Watch `completions/mean_length`: does it reason more or less as it trains?

## Level 2 · Measure the memory savings

```bash
./memwatch.sh runs/mem-actgra.csv -- pocketrl train paper-1.5b --gpus 1 --updates 5 --output runs/mem-actgra
./memwatch.sh runs/mem-dense.csv  -- pocketrl train paper-1.5b --gpus 1 --updates 5 --method dense --output runs/mem-dense
python summarize_run.py runs/mem-actgra runs/mem-dense
```

Compare the peak memory and the seconds per step. The paper measured this at 7B; here you see it at 1.5B scale,
where the difference in GiB will be smaller.

## Level 3 · Reproduce the paper

```bash
pocketrl train paper-7b --gpus 1 --seed 42 --output runs/7b-seed42        # 500 updates, 7.3 h on one RTX 5090 per the paper
pocketrl eval paper-7b --gpus 1 --checkpoint runs/7b-seed42 --samples 8 --output runs/7b-seed42-eval.jsonl
```

The paper reports 79.9% on MATH-500 for this model. It saves a checkpoint every 50 updates; if the run stops,
repeat the command with `--resume`.

## Caveats

- Everything here was tested without a GPU: the generator, the reward (with valid, invalid and malicious cases
  such as `__import__` or `**`) and the summary. **PocketRL itself was not run** when this scaffold was built.
- The cost, time and accuracy figures are the authors'. The project is recent and there are no known
  independent reproductions.
- The first run downloads the model from Hugging Face (Qwen2.5-Math-1.5B or 7B) and the paper's data.

## References

- Repo: [dualverse-ai/pocketrl](https://github.com/dualverse-ai/pocketrl) · [project page](https://dualverse-ai.github.io/pocketrl/)
- Paper: [arXiv 2611.37942](https://arxiv.org/abs/2611.37942)
- Reward and data interface: `vendor/pocketrl/docs/data.md` after setup.
