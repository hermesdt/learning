# 04 · Single-GPU RLVR starter: GRPO with Unsloth + TRL

A minimal, clean GRPO / Dr. GRPO setup on one GPU that teaches the **diagnostics and failure modes** of
RL with verifiable rewards (RLVR): prompt elicitation, dead (zero-variance) groups, length explosion and
reward hacking. The task is synthetic and checked exactly, so every number is cheap and trustworthy.

- **Task:** read a made-up customer order (2–6 lines, cancelled lines, varied phrasing, optional coupon) and
  return `{"customer", "n_items", "total_cents"}` as JSON in `<answer></answer>`. Generated from a seed: no
  real or company data.
- **Stack:** [Unsloth](https://github.com/unslothai/unsloth) 2026.12.13 (LoRA, vLLM generation with
  `UNSLOTH_VLLM_STANDBY` weight sharing) + [TRL](https://github.com/huggingface/trl) 1.20.0 `GRPOTrainer`,
  vLLM 0.33.0, torch 2.14.0. All pinned in `pyproject.toml` and `uv.lock`.
- **Model:** `unsloth/Qwen2.5-1.5B-Instruct` by default; `unsloth/Qwen2.5-3B-Instruct` as the next step.
- **Time:** 1–3 days of part-time work. **Hardware:** CPU for steps 1–2; one NVIDIA GPU with 24–32 GB
  (for example an RTX 4090/5090, or an L4/A10 in the cloud) for steps 3–6. Linux x86_64 only (vLLM).

## Files

| File | What it does | Needs |
|---|---|---|
| `task.py` | Order generator, the bare and the wrapped prompt, and the exact checker (lenient for correctness, strict for format). | stdlib |
| `make_data.py` | Writes `data/train.jsonl` (2000), `data/eval.jsonl` (300) and `data/eval_hard.jsonl` (300, hard level only). Splits use different seeds and share no order text. | stdlib |
| `rewards.py` | Two reward functions in TRL's interface, logged separately: `correctness` and `format_strict`. Also logs `task/field_acc` and `hack/*` rates. | stdlib |
| `diagnostics.py` | `Monitor` with alerts for dead-group stalls, length explosion, correctness/format trade-off, answer hedging, entropy collapse and KL drift. A TRL callback during training, or a CLI to replay a run. | stdlib (callback: transformers) |
| `train.py` | GRPO / Dr. GRPO / DAPO with LoRA. `--dry-run` prints the full config and a sample prompt without loading anything. | GPU |
| `eval.py` | `generate`: greedy completions on a held-out split with both prompt styles (GPU). `score` and `compare`: CPU. | GPU / stdlib |
| `tests/test_cpu.py` | 22 CPU tests: generator vs an independent re-parse, splits, rewards with good, bad and malicious outputs, the monitor, the train plan and eval scoring. | stdlib |

Outputs go to `data/`, `runs/` and `results/` (git-ignored).

## Steps

### Level 1 · CPU (about 1 hour)

1. **Generate data and run the tests** (no install needed, Python 3.11+):
   ```bash
   cd 04-unsloth-grpo-rlvr
   python3 make_data.py
   python3 -m unittest discover -s tests -v
   ```
2. **Read the prompts and the plan.** Compare what the model sees in each style and what TRL will get:
   ```bash
   python3 train.py --dry-run
   python3 train.py --dry-run --prompt-style wrapped --loss dr_grpo
   ```
   Then read `rewards.py` and `task.format_ok`: decide now what you would call "hacking" for this task.

### Level 2 · one GPU

3. **Install** (needs [uv](https://docs.astral.sh/uv/) and a CUDA driver that supports torch 2.14):
   ```bash
   uv sync
   uv run python -c "import unsloth, trl, vllm; print(trl.__version__, vllm.__version__)"
   ```
4. **Baseline eval before training, both prompt styles.** This is the number RL has to beat:
   ```bash
   uv run python eval.py generate --tag base
   uv run python eval.py generate --tag base-hard --data data/eval_hard.jsonl
   ```
   Each tag writes `results/<tag>.json`, so use one tag per model and split.
5. **Train.** Start short, look at the diagnostics, then run longer:
   ```bash
   uv run python train.py --max-steps 30 --run-name smoke     # measure seconds per step and peak VRAM first
   uv run python train.py --run-name grpo-bare                # 300 steps, 4 prompts x 8 completions per step
   uv run python diagnostics.py runs/grpo-bare/diag.jsonl
   ```
   Alerts also print during training with the prefix `DIAGNOSTICS`.
6. **Eval after training and separate elicitation from RL:**
   ```bash
   uv run python eval.py generate --tag grpo-bare --adapter runs/grpo-bare/lora
   python3 eval.py compare results/base.json results/grpo-bare.json
   ```

### Experiments to run (one change at a time)

| Run | Command change | What to look for |
|---|---|---|
| GRPO vs Dr. GRPO | `--loss dr_grpo --run-name drgrpo-bare` | Length over time; accuracy at equal steps. |
| Prompt it was trained on | `--prompt-style wrapped --run-name grpo-wrapped` | Does RL on the wrapped prompt still beat base/wrapped? |
| Dead groups on purpose | `--num-generations 4` and/or `--train-limit 300` with only hard rows | `frac_reward_zero_std` and the stall alert. |
| Length explosion on purpose | `--lr 2e-5 --max-completion-length 192` | `completions/clipped_ratio`, then rerun with `--mask-truncated`. |
| KL anchor | `--beta 0.04` | `kl` appears in the logs (it is not logged with `beta = 0`). |
| Bigger model | `--model unsloth/Qwen2.5-3B-Instruct` | Same comparisons; does elicitation alone already solve it? |

## What to look at

TRL 1.20.0 logs these every step (names read from `grpo_trainer.py`); `diagnostics.py` watches them:

| Metric | Healthy | Failure mode it reveals |
|---|---|---|
| `rewards/correctness/mean`, `rewards/format_strict/mean` | Both rise, or format first then correctness | One rises while the other falls: the model trades one reward for the other (**reward trade-off** alert). |
| `frac_reward_zero_std` | Well below 1 | Near 1 for many steps: every completion of a prompt got the same reward, so the advantage is 0 and nothing is learned (**dead-group stall**). Near 0 accuracy means too hard; near 1 means saturated. |
| `completions/mean_length`, `completions/clipped_ratio` | Stable or slowly changing | Length grows and many completions hit the cap (**length explosion**). With `loss_type="grpo"`, the per-sequence normalization has a known length bias (see the Dr. GRPO paper). |
| `entropy` | Falls slowly | Falls to a small share of its start: the policy is almost deterministic and groups stop varying (**entropy collapse**). |
| `kl` | Small | Only with `--beta > 0`. Large values: the policy is far from the base model. |
| `hack/multi_answer_frac`, `hack/trailing_text_frac`, `hack/no_answer_frac` | Near 0 | Hedging with several answers, chatter after the answer, or no answer at all. |
| `task/field_acc` | Rises with correctness | Rises while correctness is flat: partial progress the 0/1 reward does not see. |

### Prompt elicitation vs RL gain

`eval.py compare` prints a 2x2 table and three differences:

- **elicitation gain** = base/wrapped − base/bare: what a better prompt gives with no training.
- **RL gain on bare** = trained/bare − base/bare: what you would report naively.
- **RL beyond prompting** = trained/bare − base/wrapped: the honest number. If it is near 0 or negative,
  most of the "RL gain" was the model learning the format and instructions that a good prompt already gives.

## Expected runtime and VRAM

**Not measured here** (no GPU on the machine that built this scaffold). These are estimates; step 5's
smoke run gives you real numbers:

- **VRAM (estimate):** a 1.5B model in 16-bit is about 3 GB of weights; with standby, vLLM and training share
  them, and the rest of `--gpu-mem 0.85` goes to vLLM's KV cache and to activations. It should fit on a 24 GB
  GPU; if it does not, try `--load-in-4bit` or a lower `--gpu-mem`. 3B in 16-bit is about 6 GB of weights.
- **Time (estimate):** one step = 32 completions of up to 384 tokens plus one LoRA update. Multiply the seconds
  per step from the smoke run by 300. Budget the default run to take a few hours on one consumer GPU, and stop early
  if the diagnostics show a stall.
- **Cost on a rented GPU:** (seconds per step × steps ÷ 3600) × the hourly price of the card. Measure first.

## Traps to know before you start

- **TRL's default loss is `dapo`, not `grpo`.** `--loss grpo` sets `loss_type="grpo"` explicitly. `--loss dr_grpo`
  sets `loss_type="dr_grpo"` **and** `scale_rewards="none"`, as the Dr. GRPO paper recommends (both are native
  in TRL 1.20.0).
- **`kl` is missing from the logs by default.** TRL 1.20.0 uses `beta = 0.0` (no reference model) and logs
  `kl` only when `beta != 0`.
- **Set `UNSLOTH_VLLM_STANDBY=1` before `import unsloth`.** `unsloth_zoo` reads it at import time. `train.py`
  does this for you; do not import Unsloth earlier in your own scripts.
- **Import Unsloth before TRL.** Unsloth patches TRL's trainers on import.
- **Small groups make dead groups more likely.** With `num_generations` of 4 and an easy or very hard prompt,
  all completions often get the same reward. The default is 8.
- **The bare prompt still names the tags and keys.** Without that, the format reward would be 0 for every
  completion at the start and every group would be dead from step 1.
- **The worked example in the wrapped prompt** uses a name that the generator never produces (`Zoe Marsh`),
  so it cannot leak an answer into the eval splits.
- **Correctness is lenient on purpose** (digit strings accepted for numbers, names compared case- and
  space-insensitive, only the last `<answer>` block counts). Format is strict. That gap is what lets you see
  a trade-off between the two.
- **vLLM is pinned to 0.33.0, not the newest.** vLLM 0.34+ needs `huggingface_hub>=2.0`, which conflicts
  with `datasets<5` (Unsloth) plus `datasets>=4.7` (TRL). `uv lock` resolves 0.33.0 cleanly.
- **Do not train on `eval*.jsonl`.** `train.py` reads only `train.jsonl`.

## Optional: no local GPU

[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) has a minimal GRPO-style loop in
`tinker_cookbook/recipes/rl_loop.py`: sampling and training run on Thinking Machines' Tinker service over HTTP
(paid, needs an API key), and you keep the loop and the rewards on your laptop. You can reuse `task.py` and
`rewards.py` as its reward logic. Not tried in this project.

## What was tested and what was not

- **Ran here (CPU):** `make_data.py` (full size; splits are disjoint), `train.py --dry-run` for GRPO and
  Dr. GRPO with both prompt styles, and the 22 tests in `tests/test_cpu.py`. They check the generator against
  an independent re-parse of 500 orders, rewards with good, mis-formatted, hedged and malicious outputs (NaN,
  Infinity, deep nesting, oversized blocks, bools as ints), every monitor alert on synthetic logs, `diagnostics.py`
  replay of a `trainer_state.json`, and `eval.py` scoring and comparison. `uv lock` resolves the pinned stack.
- **Read, not run:** every `GRPOConfig` argument, logged metric name, `FastLanguageModel.from_pretrained` /
  `get_peft_model` / `load_lora` argument and the standby behavior were checked in the source of the pinned
  wheels (trl 1.20.0, unsloth 2026.12.13, unsloth_zoo 2026.12.10, transformers 5.18.0).
- **Not run (needs a GPU):** `uv sync`, model loading, training, `eval.py generate`, the callback inside a real
  trainer, vLLM 0.33.0 with standby, and all runtime and VRAM numbers.

## References

- TRL GRPO trainer: [docs](https://huggingface.co/docs/trl/grpo_trainer), `trl/trainer/grpo_config.py` in 1.20.0.
- Unsloth RL guide: [docs.unsloth.ai](https://docs.unsloth.ai/), memory-efficient RL with `UNSLOTH_VLLM_STANDBY`.
- Dr. GRPO: *Understanding R1-Zero-Like Training: A Critical Perspective*, [arXiv 2503.20783](https://huggingface.co/papers/2503.20783).
- DAPO: [arXiv 2503.14476](https://huggingface.co/papers/2503.14476) (token-level loss, masking truncated completions).
- tinker-cookbook: [`rl_loop.py`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/rl_loop.py).
